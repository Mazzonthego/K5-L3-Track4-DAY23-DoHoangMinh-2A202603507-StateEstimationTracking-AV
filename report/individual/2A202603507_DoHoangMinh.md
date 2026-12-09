# Day 23 · Báo cáo · nhánh AV

- Họ tên: Do Hoàng Minh
- MSSV: 2A202603507
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Dùng AI (agent DeepSeek Harness chạy mô hình GLM) để: cài đặt môi trường (venv, numpy/scipy/pytest), viết lời giải 7 TODO trong `av_lab/solution.py` và bonus `reid_lookup` của nhánh Robot, chạy các lệnh lab đúng thứ tự predict → chạy, và tổng hợp số từ `results.json` vào báo cáo này. Em đã đọc lại từng hàm TODO so với docstring và test để tự giải thích được cơ chế; mọi số trong báo cáo lấy từ tệp do chương trình sinh (seed tuning [401415, 684457, 174872, 458840] · seed eval [158575, 93252, 689896, 914962] theo MSSV).

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `22 passed, 2 skipped in 2.52s` (2 skip là test bonus ORU — không làm bonus này).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 6 `two_stage_associate`. Lỗi đầu tiên: khi danh sách track rỗng (đầu video) em trả `unmatched_high_dets` rỗng, khiến detection điểm cao đầu tiên không bao giờ mở được track mới — tracker không có gì để track, lượt chạy A đầu tiên cho mọi chỉ số bằng 0 (lượt này vẫn được giữ trong `results/runs.csv`). Sửa bằng cách khởi tạo `unmatched_high` = mọi detection điểm cao trước tầng 1, rồi chỉ thay bằng phần chưa ghép sau khi giải tầng 1.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán HOTA cao nhất quanh sigma_a 2.0 với r_scale 1.0-2.0: sigma_a quá nhỏ làm track trễ theo xe đổi làn/phanh (tăng FN và IDSW), quá lớn làm dự đoán rung theo nhiễu (giảm AssA). NIS_mean chỉ gần 2 (số chiều đo) ở vùng Q,R khớp nhiễu thật; ô mặc định sigma_a 1, r_scale 1 sẽ NIS cao (overconfident) vì nhiễu LiDAR thật không Gauss và lớn hơn danh định khi xa.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.382 | 0.438 | 2.657 |
| chọn | σa 4 · σR×3 | 0.563 | 0.610 | 0.522 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 2 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? NIS eval = 0.522 ≪ 2 → **chưa đủ tự tin (underconfident)**: Q, R phóng đại (σR×3 = phương sai R ×9) làm bộ lọc tin phép đo ít hơn cần, P phình to. Lưu ý NIS chỉ tính trên các cặp **đã qua gate và được ghép**: gate 9.21 cắt đuôi χ² làm NIS nghiêng thấp so với lý thuyết, còn ghép nhầm làm NIS nghiêng cao — nên khoảng kết luận rộng ±20 % là hợp lý. Ở cấu hình mặc định NIS = 2.657 > 2.4 (= 1.2×2) → **overconfident** đúng như dự đoán: R danh định đánh giá thấp nhiễu thật (nhiễu tăng theo khoảng cách, không Gauss do xe máy lượn).
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. Ô (σa 1 · σR×1) và (σa 2 · σR×2) cùng tỉ lệ σa/σR = 1 nhưng HOTA tăng 0.382 → 0.523 và NIS giảm 2.718 → 1.197. Cùng tỉ lệ nhưng khác **thang**: nhân cả Q và R lên đưa R về gần nhiễu thật (mặc định đang understate), gate rộng hơn đủ ôm nhiễu không Gauss của xe máy, và Q lớn hơn giúp vận tốc thích ứng nhanh hơn. Vậy HOTA và NIS cùng thay đổi theo thang tuyệt đối, không chỉ theo tỉ lệ.
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Đúng hai điểm: mặc định overconfident, và hướng "r_scale lớn hơn giúp". Sai hai điểm: (1) ô tối ưu là σa 4 · σR×3 (mép lưới), không phải σa 2 với σR×1–2 — em không ngờ phóng đại cả Q và R cùng lúc vẫn tiếp tục tăng HOTA; (2) em kỳ vọng NIS ≈ 2 ở vùng tốt, thực tế NIS = 0.52 (underconfident) vì bộ chọn chỉ tối ưu HOTA, còn NIS thấp là "tác dụng phụ" của R lớn.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Dùng nhiễu chọn ở A (sigma_a 4, r_scale 3), tôi đoán bậc Mahalanobis + Hungarian + ByteTrack 2 tầng cho HOTA eval cao nhất ở cả normal lẫn dense: gate Mahalanobis theo hình dạng P tách hai xe máy song song khi khoảng giữa chúng cỡ độ bất định, ByteTrack cứu detection điểm thấp sau xe buýt nên giảm FN và mất ID khi xe hiện lại. Greedy chỉ thua Hungarian ít vì sau gate mỗi track còn ít ứng viên; Euclid gate 2 m cố định nhầm nhiều hơn vì nhiễu LiDAR tăng theo khoảng cách; dense sẽ phóng đại khác biệt giữa ByteTrack và các bậc thấp hơn.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.579 | 0.669 | 7.5 | 0.532 |
| Mahalanobis · greedy · 1 tầng | 0.575 | 0.668 | 7.75 | 0.536 |
| Mahalanobis · Hungarian · 1 tầng | 0.571 | 0.661 | 9.25 | 0.525 |
| + ByteTrack 2 tầng | 0.610 | 0.722 | 7.0 | 0.578 |
| Euclid 2 m · Hungarian · 2 tầng | 0.606 | 0.711 | 5.0 | 0.577 |

- Cặp B chỉ khác một thành phần tăng HOTA nhiều nhất và cơ chế: cặp "Mahalanobis · Hungarian · 1 tầng → + ByteTrack 2 tầng" tăng **+0.039** (0.571 → 0.610) ở normal và **+0.053** (0.525 → 0.578) ở dense. Cơ chế: tầng hai dùng lại detection điểm thấp (bị che một phần, ví dụ xe sau xe buýt) mà tầng một bỏ qua, nên FN giảm mạnh (FN eval 1103.75 → 937.75) — track không bị đứt quãng nên AssA và IDF1 tăng.
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): cặp "Mahalanobis · greedy → Mahalanobis · Hungarian": 0.575 → 0.571, greedy thậm chí cao hơn 0.004. Sau gate chỉ còn 0–1 ứng viên cho phần lớn track (gate đã loại phần lớn cặp), nên hai thuật toán gần như luôn cho cùng cặp gán; khác biệt chỉ xuất hiện ở vài khung đông đặc biệt, nhỏ hơn nhiễu giữa các seed.
- `dense` có đổi kết luận không: Không. ByteTrack 2 tầng vẫn cao nhất (0.578), và khoảng cách tới các bậc 1 tầng còn **lớn hơn** ở dense (0.578 so với 0.525–0.536) — đúng như dự đoán "dense phóng đại lợi ích của ByteTrack". Ngược lại, Mahalanobis so với Euclid gần như hoán đổi thứ hạng giữa hai mật độ (0.575 vs 0.579 ở normal; 0.536 vs 0.532 ở dense) — chênh nhỏ hơn nhiễu seed, nên kết luận trung thực là "tương đương khi R đã chỉnh".

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Dùng cấu hình B chọn, tôi đoán max_age dài (40) giữ track xuyên quãng ngắn bị xe buýt che nên giảm IDSW và nhóm gap_2_10, còn 7 s dừng của xe buýt (70 bước) vẫn dài hơn mọi max_age trong lưới nên xe sau xe buýt vẫn có thể đổi ID; max_age 3 xoá track sớm tăng FN và IDSW. n_init 1 mở track sớm giảm FN nhưng tăng FP do bóng ma và biển báo; n_init 5 an toàn hơn về FP. Tôi kỳ vọng bộ chọn ưu tiên n_init 1-3 với max_age 40.

- Cấu hình chọn, FP và IDSW so với mặc định (eval): chọn `n_init 1 · max_age 10` — HOTA 0.631, IDF1 0.741, MOTA 0.645, **FP 35.5 (mặc định 19.75, +15.75)**, **IDSW 9.25 (mặc định 7.0, +2.25)**.
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): n_init 1 mở ID ngay khung đầu → giảm FN (track confirmed sớm hơn được xuất), MOTA tăng 0.625 → 0.645, nhưng bóng ma/biển báo thành track thật hơn nên FP tăng gần gấp đôi. max_age dài thì **sai như dự đoán**: max_age 40 (với n_init 1) cho HOTA tuning 0.585 ≈ 0.586 của max_age 10 nhưng IDSW tăng gấp đôi (23.25 so với 11.5) — track coast quá dài "ôm" nhầm detection của xe máy đang lượn ngang. Quãng che 7 s của xe buýt (≈70 bước) dài hơn mọi max_age trong lưới nên xe sau xe buýt vẫn đổi ID (ví dụ trong diagnose: seed 401415, t = 13.3 s, xe buýt actor 1 đổi ID 9 → 2 sau gap 122 bước).

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_10 / gap_11plus / bike / pair_bikes / after_occlusion):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 401415 | 22 | 6 | 12 | 4 | 20 | 2 | 8 | 2 |
| 684457 | 4 | 1 | 3 | 0 | 4 | 0 | 2 | 0 |
| 174872 | 3 | 0 | 2 | 1 | 2 | 1 | 1 | 0 |
| 458840 | 27 | 12 | 7 | 8 | 26 | 1 | 13 | 13 |
| **tổng** | **56** | **19** | **24** | **13** | **52** | **4** | **24** | **15** |

- Loại đổi ID nhiều nhất và giải thích: 52/56 sự kiện là **xe máy**; 24 sự kiện đi kèm cờ `pair_bikes` (hai xe máy song song), 24 rơi vào `gap_2_10` (mất dấu 2–10 bước). Cơ chế: hai xe máy chạy sát nhau (cách > 1 m) với độ bất định track cùng cỡ; khi một xe lượn mất phép đo vài khung rồi hiện lại, đo vuông góc với hướng bay của P gần như bằng nhau cho cả hai xe → gán nhầm. `after_occlusion` 15 sự kiện tập trung ở seed 458840 (13) — xe máy bò qua phía xe buýt đang dừng.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem. Nếu có 0 lần đổi ID, ghi số 0 và mô tả một tình huống có nguy cơ đổi ID trong trình xem: **seed 458840, t = 0.8 s, xe máy actor 17: ID 2 → 9 (gap 1 bước, `pair_bike = True`)** — cặp xe máy song song (actor 17 và 18) đổi ID cho nhau liên tục ở giây 0.8–4.3, mở bằng `results/view_tuning0_normal.html` ở thời điểm 0.8 s thấy hai box track màu tráo nhau. Ví dụ thứ hai: seed 401415, t = 13.3 s, xe buýt actor 1: ID 9 → 2 sau gap 122 bước (quãng dừng đón khách).
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): trạng thái hiện tại `[px, py, vx, vy]` không phân biệt được hai xe máy sát nhau cùng hướng. Cần thêm **đặc trưng ngoại hình/kích thước riêng của từng vật** (chiều dài, bản داخل LiDAR, hoặc descriptor ngoại hình như nhánh Robot) hoặc **nhận dạng hướng lượn (heading/yaw-rate)** để gate phân biệt hai vật khi khoảng cách nhỏ hơn độ bất định; thí nghiệm D dưới cho thấy chỉ siết ngưỡng gate là chưa đủ.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`):

> Giả thuyết: siết gate Mahalanobis từ 9.21 (chi2 99%) xuống 5.99 (chi2 95%) sẽ giảm đổi ID ở nhóm xe máy (pair_bikes, swap_0gap) vì A cho thấy bộ lọc underconfident (NIS 0.5, P phình to) làm gate 9.21 quá rộng: track xe máy này chấp nhận detection của xe máy sát bên. Đổi lại gate chặt có thể mất re-acquisition sau che dài (gap_11plus tăng) và giảm HOTA; đo trên tuning cả normal lẫn dense trước khi chốt.

- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`: hai lần thử, cùng một thay đổi chính (`gate`), hai mức: `gate-599` (5.99) cho HOTA tuning normal 0.562, dense 0.548; `gate-400` (4.0) cho 0.547 / 0.537 — so với C-chosen 0.586 / 0.549. Cả hai đều **kém hơn** C-chosen, gate 4.0 tệ hơn 5.99 rõ (IDSW tuning normal 24.25 so với 13.5), nên chọn nhãn ít tệ nhất `gate-599` để đo eval một lần và kết luận trung thực.
- Thay đổi (nội dung tệp JSON): `configs/my-gate599.json` = `{"gate": 5.99}` (một thay đổi chính; C-chosen đã đủ điều kiện vòng đời nên không cần khóa phụ).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.586 | 0.549 | 0.631 | 0.596 | 9.25 |
| của bạn (nhãn đã `--final`, gate-599) | 0.562 | 0.548 | 0.620 | 0.574 | 11.0 |

- Kết luận và cơ chế (kể cả khi không cải thiện): **Không cải thiện** — HOTA eval giảm 0.011 (normal) và 0.022 (dense), IDSW eval normal tăng 9.25 → 11.0, đúng chiều lo ngại "mất re-acquisition" trong dự đoán. Cơ chế: gate chặt khiến track xe máy vừa mất dấu vài khung **không ghép lại được với chính nó** (cặp đúng bị loại ở tầng một lẫn tầng hai), track cũ chết hoặc coast lạc, rồi mở ID mới — tức gate không phải nguyên nhân chính của swap; nguyên nhân là hai vật quá giống nhau trong không gian đo. NIS ≈ 0.5 (underconfident) là **triệu chứng** của nhiễu không Gauss + mô hình CV hạn chế, không phải bằng chứng "gate lỏng". Bài học: khi NIS < 2, hướng sửa đúng là thêm thông tin phân biệt (ngoại hình), không phải siết ngưỡng.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: ở bảng D eval normal, **gate-599 có MOTA 0.648 cao hơn C-chosen 0.645, nhưng HOTA thấp hơn rõ (0.620 so với 0.631) và IDF1 thấp hơn (0.725 so với 0.741)**. Vì sao: MOTA = 1 − (FN + FP + IDSW)/GT chỉ đếm mỗi lần đổi ID trừ đúng 1 và chỉ xét ngưỡng IoU 0.5, nên gate chặt "nuôi" được nhiều cặp ghép đạt ngưỡng thô (MOTP thậm chí nhích lên) dù association tồi hơn; HOTA quét α từ 0.05 tới 0.95 (AssA đo chất lượng nối ID ở mọi ngưỡng khắt khe) và IDF1 ghép toàn cục mỗi vật một ID, nên phạt nặng việc track coast lạc và ghép nhầm — đúng hiện tượng IDSW 11.0 so với 9.25 và Frag tăng (403.5 so với 398.5 ở tuning) mà MOTA gần như không thấy.

# Nhánh phụ

Làm thêm nhánh Robot trong cùng fork, cùng MSSV `2A202603507`. `python -m pytest -q tests` (robot): `27 passed in 2.11s` (gồm bonus `reid_lookup`). Kết quả dưới lấy từ `src/robot/results.json` và `src/robot/results/*.csv` (seed tuning [493246, 774276, 186467, 401842] · seed eval riêng theo MSSV).

## Bộ lọc · thí nghiệm A (Robot)

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.286 | 0.297 | 2.595 |
| chọn | q 1.2 · r 0.03 | 0.318 | 0.324 | 4.526 |

- NIS của cấu hình chọn = 4.526, gần 4 (số chiều phép đo, ngưỡng nhất quán 3.2–4.8) → bộ lọc **vừa** ở vùng chọn; r 0.015 cho NIS 12.8–27.3 (overconfident), đúng cơ chế detector jitter lớn hơn khai báo. Ba ô cùng tỉ lệ q/r = 20 — (0.3, 0.015), (0.6, 0.03), (1.2, 0.06) — cho HOTA gần như bằng nhau (0.303 / 0.304 / 0.304) nhưng NIS khác hẳn (27.3 → 7.1 → 1.9): HOTA phụ thuộc **tỉ lệ** Q/R (hình dạng bộ lọc), còn NIS phụ thuộc độ khớp **tuyệt đối** của R với nhiễu detector thật (jitter tính bằng px, không theo h).
- Dự đoán đúng: tối ưu nằm đúng vùng q 0.6–1.2, r 0.03–0.06 như dự đoán (chọn mép q 1.2 · r 0.03).

## Liên kết · thí nghiệm B (Robot)

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.309 | 0.364 | 150 | 0.272 |
| IoU · Hungarian · 1 tầng | 0.308 | 0.364 | 149 | 0.271 |
| + ByteTrack 2 tầng | 0.324 | 0.376 | 149 | 0.281 |
| + ngoại hình (ReID) | 0.325 | 0.379 | 143 | 0.284 |
| + bù chuyển động camera (CMC) | 0.399 | 0.427 | 80.75 | 0.350 |
| + ReID + CMC | 0.404 | 0.432 | 73.25 | 0.358 |

- Cặp chỉ khác một thành phần tăng HOTA nhiều nhất: "+ ByteTrack → + CMC": **+0.075** (0.324 → 0.399; dense +0.069), IDSW giảm gần một nửa (149 → 80.75). Cơ chế: robot quay làm cả ảnh trượt vài chục px mỗi khung, box dự đoán lệch khỏi người nên IoU sập — CMC dời tâm box theo yaw odometry sửa đúng cơ chế hệ thống này (`while_turning` 233/339 lần đổi ID trong diagnose). ReID đơn lẻ gần như không giúp (+0.001) nhưng trên nền CMC vẫn cộng thêm (+0.005). Hungarian vs greedy: 0.308 vs 0.309 — sau gate IoU mỗi track còn rất ít ứng viên, giống kết luận nhánh AV.
- `dense` không đổi kết luận: ReID + CMC vẫn cao nhất (0.358).

## Vòng đời · thí nghiệm C (Robot)

- Chọn `n_init 1 · max_age 30`: eval HOTA 0.419, IDF1 0.435, MOTA 0.698, FP 11.25 (mặc định n_init 3: HOTA 0.404, FP 5.0), IDSW 83.5 (73.25). Đánh đổi giống AV: n_init 1 giảm FN nhưng tăng FP; max_age 60 không hơn max_age 30 (tuning 0.422 so với 0.425) vì track coast khi robot quay dễ ôm nhầm người khác.

## Lỗi còn lại · diagnose (Robot)

Bảng `diagnose` (tuning, normal, tổng 4 seed): id_changes **339** — swap_0gap **22**, gap_2_29 **157**, reentry_30plus **160**, while_turning **233**, lookalike **35**.

- Nhóm nhiều nhất: `while_turning` (233/339) — robot quay là nguyên nhân chính, CMC giảm mạnh nhưng chưa hết; `reentry_30plus` 160 lần — người rời khung > 3 s (max_age 30) bị xoá track và mở ID mới. Ví dụ cụ thể trong `results/diagnose_tuning_events.csv`: seed 493246, t = 8.5 s, person 4: ID 1 → 21 sau gap 46 khung (`turning = True`) — người rời khung lúc robot đang quay rồi hiện lại sau hơn 4 s, mở bằng `results/view_tuning0_normal.html`.
- Tracker cần thêm: re-ID dài hạn (thí nghiệm D dưới) cho reentry; và ước lượng chuyển động camera từ feature thay vì chỉ yaw để giảm lệch trục dọc khi robot vừa quay vừa tiến.

## Thí nghiệm D (mở) · Robot

- Giả thuyết (chép `predictions.D.text`):

> Gia thuyet: bat reid_memory 60 (gallery nho dac trung EMA cua track confirmed da xoa trong 6 s) se giam nhom reentry_30plus (160/339 lan doi ID trong diagnose) vi max_age 30 chi giu track 3 s: nguoi roi khoi khung khi robot quay roi quay lai sau hon 3 s bi mo ID moi, reid_lookup tra lai ID cu khi 1-cos duoi 0.15. Canh bao lookalike (35 su kien): hai nguoi mac giong nhau co the bi nham nen IDSW co the tang; do ca HOTA, IDF1, IDSW tren tuning normal va dense truoc khi chot.

- Các lần thử trên tuning: `reid-60` (`configs/my-reid60.json` = `{"reid_memory": 60}`) HOTA tuning normal 0.452, dense 0.402; `reid-150` (`configs/my-reid150.json` = `{"reid_memory": 150}`) 0.497 / 0.435 — so với C-chosen 0.425 / 0.378. Chọn `reid-150` vì cao nhất; gallery nhớ 15 s phủ được phần lớn quãng mất dấu reentry.
- Thay đổi: một khóa chính `reid_memory: 150` (điều kiện `appearance: true` đã có sẵn trong cấu hình C-chosen nên không cần khóa phụ).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.425 | 0.378 | 0.419 | 0.378 | 83.5 |
| của bạn (nhãn đã `--final`, reid-150) | 0.497 | 0.435 | 0.492 | 0.437 | 61.0 |

- Kết luận và cơ chế: **cải thiện rõ** — eval normal HOTA +0.073, IDF1 0.435 → 0.571, IDSW 83.5 → 61.0; dense +0.059. Cơ chế khớp diagnose: track confirmed bị xoá vẫn để lại đặc trưng EMA trong gallery 150 khung; khi người quay lại, `reid_lookup` trả ID cũ nên không mở ID mới. Cảnh báo lookalike kiểm tra bằng số: FP eval normal **không đổi** (11.25 = 11.25) và IDSW **giảm**, nên trên tổng thể không thấy dấu hiệu nhận nhầm hai người mặc giống nhau gây hại; rủi ro vẫn còn ở từng sự kiện đơn lẻ (35 sự kiện lookalike trong diagnose).

## So sánh hai nhánh

- Cặp B chỉ khác một thành phần cải thiện nhiều nhất: **AV: ByteTrack 2 tầng** — HOTA eval normal 0.571 → 0.610 (+0.039), dense 0.525 → 0.578 (+0.053); **Robot: CMC** — 0.324 → 0.399 (+0.075), dense 0.281 → 0.350 (+0.069).
- Hai cảnh đòi hai loại thông tin khác nhau. Cảnh AV khó nhất là **xe bị che** (xe buýt dừng 7 s che toàn làn): detection vẫn có nhưng điểm thấp — ByteTrack thắng vì **dùng lại thông tin có sẵn mà tầng một bỏ đi** (FN eval giảm 1103.75 → 937.75). Cảnh Robot khó nhất là **camera quay**: box dự đoán lệch khỏi người ở mức hàng chục px nên IoU sập — CMC thắng vì **bổ sung thông tin từ ngoài ảnh** (yaw odometry) sửa nguyên nhân hệ thống, giảm cả FP lẫn IDSW (149 → 80.75). Nói cách khác: AV cần tận dụng detection yếu, Robot cần bù chuyển động nền; trong khi đó Hungarian so với greedy gần như vô ứng viên ở cả hai cảnh (0.571/0.575 AV; 0.308/0.309 Robot) vì gate đã lọc bớt ứng viên trước khi gán.
