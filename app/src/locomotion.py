"""확장: 이동 궤적 복원 + 발 고정 (학습 없는 후처리).

입력은 프레임별 SMAL 로컬 회전(카메라 좌표, OpenCV: y가 아래). 카메라가 동물을 따라 움직이는 영상이 많아
카메라 기준 위치(cam_t)는 실제 이동을 잘 나타내지 못한다. 그래서 "땅에 닿은 발은 움직이지 않는다"는 가정으로
몸의 이동을 거꾸로 계산한다.

1. 지면 추정: 프레임마다 가장 낮은 발 위치들에 평면을 맞추고, 그 평면이 수평(위 = -y)이 되도록 몸 전체를 돌린다.
2. 접지 검출: 지면과의 높이가 다리 길이의 일정 비율 이하인 발 (짧은 끊김·튐은 정리).
3. 궤적: 두 프레임 연속 접지한 발들의 수평 이동량 중앙값의 반대가 몸의 이동. 접지가 없는 공중 구간은 앞뒤 속도로 채움.
4. 발 고정: 접지 구간마다 발 목표 위치를 고정하고, 다리 관절(어깨/엉덩이~발목)을 CCD IK로 조금씩 돌려 맞춘다.
   구간 경계는 몇 프레임에 걸쳐 섞어 튀지 않게 한다.

SMAL 발 관절: 10(앞왼), 14(앞오), 20(뒤왼), 24(뒤오). 다리 사슬: 7-8-9-10, 11-12-13-14, 17-18-19-20, 21-22-23-24.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

PAWS = (10, 14, 20, 24)
CHAINS = {10: (7, 8, 9), 14: (11, 12, 13), 20: (17, 18, 19), 24: (21, 22, 23)}
UP = np.array([0.0, -1.0, 0.0])  # OpenCV 카메라 좌표에서 위


def fk(rots, J, parents):
    """rots [..., NJ, 3, 3] 로컬 회전 → 전역 회전, 관절 위치 (루트 = J[0])."""
    NJ = len(parents)
    Rg = np.empty_like(rots)
    P = np.empty(rots.shape[:-2] + (3,))
    for j in range(NJ):
        p = parents[j]
        if p < 0:
            Rg[..., j, :, :] = rots[..., j, :, :]
            P[..., j, :] = J[j]
        else:
            Rg[..., j, :, :] = Rg[..., p, :, :] @ rots[..., j, :, :]
            P[..., j, :] = P[..., p, :] + np.einsum("...ab,b->...a", Rg[..., p, :, :], J[j] - J[p])
    return Rg, P


def rot_between(a, b):
    """a를 b 방향으로 돌리는 최소 회전 행렬."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_angle_clamp(Rm, max_rad):
    """회전 행렬의 각도를 max_rad로 제한 (IK 한 번에 크게 꺾이지 않게)."""
    ang = np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))
    if ang <= max_rad or ang < 1e-9:
        return Rm
    axis = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(ang))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(max_rad) * K + (1 - np.cos(max_rad)) * K @ K


def clean_contacts(c, min_len=3, max_gap=2):
    """짧은 끊김(max_gap 이하)을 메우고 짧은 접지(min_len 미만)는 버린다."""
    c = c.copy()
    for k in range(c.shape[1]):
        x = c[:, k]
        idx = np.where(x)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap + 1:
                x[a:b] = True
        t = 0
        while t < len(x):
            if x[t]:
                s = t
                while t < len(x) and x[t]:
                    t += 1
                if t - s < min_len:
                    x[s:t] = False
            else:
                t += 1
    return c


def segments(x):
    out, t = [], 0
    while t < len(x):
        if x[t]:
            s = t
            while t < len(x) and x[t]:
                t += 1
            out.append((s, t))
        else:
            t += 1
    return out


def skate(Pw, contact, fps):
    """접지 중인 발의 평균 수평 속도 (단위/초). 0에 가까울수록 미끄러짐이 적다."""
    v = np.linalg.norm(np.diff(Pw[:, PAWS][..., [0, 2]], axis=0), axis=-1) * fps
    both = contact[1:] & contact[:-1]
    return float(v[both].mean()) if both.any() else float("nan")


def apply_locomotion(rots, J, parents, fps, contact_ratio=0.12, ik_iters=12, blend=3, lock=True):
    """rots [T, NJ, 3, 3] → (rots_out, root_t [T, 3], info). root_t는 J[0] 기준 이동량 (OpenCV, 지면 수평화 후)."""
    rots = rots.copy()
    T = len(rots)
    leg = np.mean([sum(np.linalg.norm(J[c] - J[parents[c]]) for c in (*CHAINS[p][1:], p)) for p in PAWS])

    # 1. 지면 수평화
    for _ in range(2):
        _, P = fk(rots, J, parents)
        paws = P[:, PAWS]
        h = paws @ UP
        low = paws[np.arange(T), h.argmin(1)]
        keep = (low @ UP) <= np.percentile(low @ UP, 60)  # 공중 구간 제외
        pts = low[keep] - low[keep].mean(0)
        n = np.linalg.svd(pts)[2][-1]
        n = n if n @ UP > 0 else -n
        R_lvl = rot_between(n, UP)
        rots[:, 0] = R_lvl @ rots[:, 0]
    tilt = float(np.degrees(np.arccos(np.clip(n @ UP, -1, 1))))

    # 2. 접지 검출
    _, P = fk(rots, J, parents)
    h = P[:, PAWS] @ UP
    ground = float(np.percentile(h.min(1), 5))
    low = median_filter((h - ground) < contact_ratio * leg, size=(3, 1))
    contact = clean_contacts(low)

    # 3. 궤적: 접지 발의 수평 이동을 상쇄. 궤적을 구한 뒤 "실제로 거의 안 움직이는 발"만 접지로 다시 골라 반복
    d = np.diff(P[:, PAWS], axis=0)
    d[..., 1] = 0
    for it in range(3):
        vel = np.full((T, 3), np.nan)
        vel[0] = 0
        for t in range(1, T):
            m = contact[t] & contact[t - 1]
            if m.any():
                vel[t] = -np.median(d[t - 1][m], axis=0)
        ok = ~np.isnan(vel[:, 0])
        for k in (0, 2):  # 접지가 없는 구간은 앞뒤 속도로 선형 보간
            vel[:, k] = np.interp(np.arange(T), np.where(ok)[0], vel[ok, k])
        vel[:, 1] = 0
        vel = gaussian_filter1d(vel, 1.5, axis=0, mode="nearest")
        if it == 2:
            break
        # 월드 기준 발 속도 = 제자리 발 이동 + 몸 이동. 몸 속도의 절반 + 다리 길이 20%/초 미만이면 접지
        wv = np.linalg.norm(d + vel[1:, None], axis=-1) * fps
        wv = np.concatenate([wv[:1], wv])
        vthr = 0.5 * np.median(np.linalg.norm(vel, axis=1)) * fps + 0.2 * leg
        contact = clean_contacts(low & (wv < vthr))
    root_t = np.cumsum(vel, axis=0)
    root_t[:, 1] = 0.0  # 높이는 제자리 높이 유지 (지면 높이는 info["ground_height"])

    Pw = P + root_t[:, None]
    info = {"leg_length": float(leg), "ground_height": ground, "tilt_corrected_deg": tilt,
            "contact_ratio": float(contact.mean()), "flight_frames": int((~contact.any(1)).sum()),
            "path_length": float(np.linalg.norm(np.diff(root_t[:, [0, 2]], axis=0), axis=1).sum()),
            "skate_inplace": skate(P, contact, fps), "skate_before_lock": skate(Pw, contact, fps)}

    # 4. 발 고정 (CCD IK)
    if lock:
        weight = np.zeros((T, len(PAWS)))
        target = np.zeros((T, len(PAWS), 3))
        for k, paw in enumerate(PAWS):
            for s, e in segments(contact[:, k]):
                tgt = Pw[s:e, paw].mean(0)
                tgt = tgt - UP * ((tgt @ UP) - ground)  # 지면 높이로
                lo, hi = max(0, s - blend), min(T, e + blend)
                for t in range(lo, hi):
                    w = 1.0 if s <= t < e else 1 - (s - t if t < s else t - e + 1) / (blend + 1)
                    if w > weight[t, k]:
                        weight[t, k], target[t, k] = w, tgt
        for t in range(T):
            for k, paw in enumerate(PAWS):
                w = weight[t, k]
                if w <= 0:
                    continue
                cur = Pw[t, paw]
                goal = cur + w * (target[t, k] - cur)
                for _ in range(ik_iters):
                    Rg, Pt = fk(rots[t], J, parents)
                    Pt = Pt + root_t[t]
                    if np.linalg.norm(Pt[paw] - goal) < 1e-3 * leg:
                        break
                    for j in reversed(CHAINS[paw]):
                        Rg, Pt = fk(rots[t], J, parents)
                        Pt = Pt + root_t[t]
                        dR = axis_angle_clamp(rot_between(Pt[paw] - Pt[j], goal - Pt[j]), np.radians(8))
                        pj = parents[j]
                        rots[t, j] = Rg[pj].T @ dR @ Rg[j]
        _, P2 = fk(rots, J, parents)
        Pw2 = P2 + root_t[:, None]
        info["skate_after_lock"] = skate(Pw2, contact, fps)
        info["contact_height_err_after"] = float(np.abs((Pw2[:, PAWS] @ UP) - ground)[contact].mean())
    info["contact_height_err_before"] = float(np.abs((Pw[:, PAWS] @ UP) - ground)[contact].mean())
    info["contacts"] = contact.astype(int).tolist()
    return rots, root_t, info
