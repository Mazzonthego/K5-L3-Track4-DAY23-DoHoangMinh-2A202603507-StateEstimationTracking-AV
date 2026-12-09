"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.size // 2                      # số đại lượng vị trí (ở đây n = 4: cx, cy, w, h)
    I_n = np.eye(n)
    F = np.zeros((2 * n, 2 * n))         # F = [[I, dt I], [0, I]]
    F[:n, :n] = I_n
    F[:n, n:] = dt * I_n
    F[n:, n:] = I_n
    G = np.zeros((2 * n, n))             # G = [[dt^2/2 I], [dt I]]
    G[:n, :] = 0.5 * dt ** 2 * I_n
    G[n:, :] = dt * I_n
    sa = np.atleast_1d(np.asarray(sigma_a, dtype=float))
    if sa.size == 1:                     # sigma_a là số: cùng σa cho mọi trục
        sa = np.full(n, sa[0])
    Q = (G * sa ** 2) @ G.T              # G @ diag(sa^2) @ G.T (mỗi trục một σa riêng)
    return F @ x, F @ P @ F.T + Q
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)
    y = z - H @ x                        # innovation (lỗi dự đoán trên không gian đo)
    Sm = H @ P @ H.T + R                 # hiệp phương sai innovation
    K = P @ H.T @ np.linalg.inv(Sm)      # Kalman gain
    x_new = x + K @ y
    I_KH = np.eye(x.size) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T   # dạng Joseph: luôn đối xứng, xác định dương
    P_new = 0.5 * (P_new + P_new.T)           # dọn lỗi làm tròn số
    nis = float(y @ np.linalg.solve(Sm, y))   # NIS = y^T S^-1 y (kỳ vọng ≈ 4 với z 4 chiều)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    tb = np.asarray(track_boxes, dtype=float).reshape(-1, 4)
    db = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    T, D = tb.shape[0], db.shape[0]
    cost = np.full((T, D), INF_COST)
    for i in range(T):
        ax1, ay1, ax2, ay2 = tb[i]
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j in range(D):
            bx1, by1, bx2, by2 = db[j]
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            iw = min(ax2, bx2) - max(ax1, bx1)     # chiều rộng phần giao
            ih = min(ay2, by2) - max(ay1, by1)     # chiều cao phần giao
            if iw > 0.0 and ih > 0.0:
                inter = iw * ih
                union = area_a + area_b - inter
                iou = inter / union if union > 0.0 else 0.0
                if iou >= min_iou:                 # gate: IoU đủ mới ghép được
                    cost[i, j] = 1.0 - iou
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, dtype=float)
    n_rows, n_cols = cost.shape
    matches: list[tuple[int, int]] = []
    if n_rows and n_cols:
        # gate TRƯỚC khi giải: ô > max_cost thành INF để LSA không chọn chúng
        masked = np.where(cost > max_cost, INF_COST, cost)
        if method == "hungarian":
            rows, cols = linear_sum_assignment(masked)
            for r, c in zip(rows, cols):
                if masked[r, c] <= max_cost:   # bỏ cặp vẫn > max_cost sau khi giải
                    matches.append((int(r), int(c)))
        else:                                  # greedy: luôn lấy cặp còn lại có cost nhỏ nhất
            used_r: set[int] = set()
            used_c: set[int] = set()
            entries = [(cost[r, c], r, c) for r in range(n_rows) for c in range(n_cols)
                       if cost[r, c] <= max_cost]
            entries.sort(key=lambda t: (t[0], t[1], t[2]))
            for _, r, c in entries:
                if r in used_r or c in used_c:
                    continue
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    unmatched_rows = [r for r in range(n_rows) if r not in matched_r]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_c]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if track["state"] == "deleted":
        return track
    if matched:
        track["hits"] = track.get("hits", 0) + 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"       # đủ n_init lần ghép → confirmed
    else:
        track["time_since_update"] = track.get("time_since_update", 0) + 1
        if track["state"] == "tentative":
            track["state"] = "deleted"         # tentative mất dấu một khung là xoá ngay (DeepSORT)
        elif track["time_since_update"] > max_age:
            track["state"] = "deleted"         # confirmed chỉ xoá khi quá max_age
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    scores = np.asarray(det_scores, dtype=float)
    high_dets = [j for j in range(scores.size) if scores[j] >= high]
    low_dets = [j for j in range(scores.size) if low <= scores[j] < high]

    matches: list[tuple[int, int]] = []
    remaining = list(track_idx)
    unmatched_high = list(high_dets)     # chưa ghép track nào: mọi det điểm cao đều tự do

    # Tầng 1: mọi track × detection điểm cao, gate rộng (1 - min_iou)
    if remaining and high_dets:
        c1 = np.asarray(cost_fn(remaining, high_dets), dtype=float)
        m1, _, uc1 = associate(c1, method=method, max_cost=max_cost_1)
        matched1 = {remaining[r] for r, _ in m1}
        matches.extend((remaining[r], high_dets[c]) for r, c in m1)
        remaining = [t for t in remaining if t not in matched1]
        unmatched_high = [high_dets[c] for c in uc1]   # det điểm cao tầng 1 không ghép được

    # Tầng 2: track còn lại × detection điểm thấp, gate chặt hơn (0.5)
    if remaining and low_dets:
        c2 = np.asarray(cost_fn(remaining, low_dets), dtype=float)
        m2, _, _ = associate(c2, method=method, max_cost=max_cost_2)
        matched2 = {remaining[r] for r, _ in m2}
        matches.extend((remaining[r], low_dets[c]) for r, c in m2)
        remaining = [t for t in remaining if t not in matched2]

    # Detection điểm thấp chưa ghép bị bỏ; chỉ detection điểm cao được mở track mới
    return matches, remaining, unmatched_high
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, dtype=float)
    cost = iou_c.copy()
    T, D = iou_c.shape
    if T == 0 or D == 0:
        return cost
    te = np.asarray(track_emb, dtype=float).reshape(T, -1)
    de = np.asarray(det_emb, dtype=float).reshape(D, -1)
    te = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-12)   # đã chuẩn hoá, phòng số
    de = de / np.maximum(np.linalg.norm(de, axis=1, keepdims=True), 1e-12)
    d_app = 1.0 - te @ de.T                  # khoảng cách ngoại hình = 1 - cos
    for i in range(T):
        for j in range(D):
            if iou_c[i, j] >= INF_COST:      # gate IoU đã loại: giữ nguyên INF
                continue
            d = d_app[i, j]
            if d > app_thresh or iou_c[i, j] > proximity:
                d = 1.0                      # ngoại hình vô dụng: box quá xa hoặc nhìn khác nhau
            else:
                d = d / 2.0                  # luật BoT-SORT: nửa khoảng cách ngoại hình
            cost[i, j] = min(iou_c[i, j], max(d, 0.0))
    return cost
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    det_emb = np.asarray(det_emb, dtype=float)
    if track_emb is None:
        e = det_emb.copy()                   # lần đầu: lấy luôn đặc trưng của detection
    else:
        e = alpha * np.asarray(track_emb, dtype=float) + (1.0 - alpha) * det_emb
    n = np.linalg.norm(e)
    if n > 0.0:
        e = e / n                            # luôn chuẩn hoá về độ dài 1
    return e
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x = np.asarray(x, dtype=float).copy()    # trả trạng thái mới, không sửa x đầu vào
    Hm = np.asarray(Hmat, dtype=float)
    p = Hm @ np.array([x[0], x[1], 1.0])     # toạ độ thuần nhất của tâm box
    x[0] = p[0] / p[2]                       # chia cho thành phần thứ ba (chiếu phối cảnh)
    x[1] = p[1] / p[2]
    return x                                 # giữ nguyên w, h và vận tốc
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None
    f = np.asarray(det_emb, dtype=float)
    f = f / max(np.linalg.norm(f), 1e-12)        # det_emb coi như đã chuẩn hoá, phòng số
    best_id, best_d = None, None
    for tid, emb in gallery:
        e = np.asarray(emb, dtype=float)
        e = e / max(np.linalg.norm(e), 1e-12)
        d = float(1.0 - float(e @ f))            # khoảng cách ngoại hình = 1 - cos
        if best_d is None or d < best_d:
            best_id, best_d = tid, d             # phần tử gần nhất trong gallery
    return best_id if best_d is not None and best_d <= max_dist else None
    # <<< BONUS
