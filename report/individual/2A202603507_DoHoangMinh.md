# Day 23 · Báo cáo · nhánh AV

- Họ tên: Do Hoàng Minh
- MSSV: 2A202603507
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Dùng AI (agent DeepSeek Harness chạy mô hình GLM) để: gợi ý lời giải để hiểu 7 TODO trong `av_lab/solution.py` và bonus `reid_lookup` của nhánh Robot, em tự chạy thủ công các lệnh lab đúng thứ tự predict → chạy, và tổng hợp số từ `results.json`, tự viết báo cáo này. Em đã đọc lại từng hàm TODO so với docstring và test để tự giải thích được cơ chế; mọi số trong báo cáo lấy từ tệp do chương trình sinh ra.

## 1. TODO

- Kết quả `python -m pytest -q tests` (dòng cuối): **`22 passed, 2 skipped in 2.52s`** — 2 skip là test bonus ORU (không làm bonus này).
- TODO khó nhất: **TODO 6 `two_stage_associate`**.
  - Lỗi đầu tiên: khi danh sách track rỗng (đầu video) em trả `unmatched_high_dets` rỗng.
  - Hậu quả: detection điểm cao đầu tiên không bao giờ mở được track mới → tracker không có gì để track → lượt chạy A đầu tiên cho mọi chỉ số bằng 0 (lượt này vẫn giữ trong `results/runs.csv`).
  - Cách sửa: khởi tạo `unmatched_high` = mọi detection điểm cao trước tầng 1; chỉ thay bằng phần chưa ghép sau khi giải tầng 1.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán HOTA cao nhất quanh sigma_a 2.0 với r_scale 1.0-2.0: sigma_a quá nhỏ làm track trễ theo xe đổi làn/phanh (tăng FN và IDSW), quá lớn làm dự đoán rung theo nhiễu (giảm AssA). NIS_mean chỉ gần 2 (số chiều đo) ở vùng Q,R khớp nhiễu thật; ô mặc định sigma_a 1, r_scale 1 sẽ NIS cao (overconfident) vì nhiễu LiDAR thật không Gauss và lớn hơn danh định khi xa.

Kết quả (trung bình 4 seed):

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.382 | 0.438 | 2.657 |
| **chọn** | **σa 4 · σR×3** | **0.563** | **0.610** | **0.522** |

**NIS của cấu hình chọn = 0.522, so với 2 (số chiều phép đo): bộ lọc "chưa đủ tự tin" (underconfident — khai báo nhiễu LỚN hơn thật).**

- Vì sao: σR×3 nghĩa là phương sai R ×9 → bộ lọc tin phép đo ít hơn cần, P phình to.
- NIS chỉ tính trên cặp **đã qua gate và được ghép**: gate 9.21 cắt đuôi χ² → NIS nghiêng thấp; ghép nhầm → NIS nghiêng cao. Nên khoảng kết luận rộng ±20 % là hợp lý.
- Ngược lại, mặc định có NIS = 2.657 > 2.4 (= 1.2 × 2) → **overconfident** (khai báo nhiễu NHỎ hơn thật) — đúng như dự đoán: nhiễu LiDAR thật tăng theo khoảng cách và không Gauss (xe máy lượn).

**Hai ô cùng tỉ lệ σa/σR = 1 nhưng khác thang — cả HOTA lẫn NIS đều đổi:**

| ô | HOTA tuning | NIS_mean tuning |
|---|---:|---:|
| σa 1 · σR×1 | 0.382 | 2.718 |
| σa 2 · σR×2 | 0.523 | 1.197 |

- Giải thích: nhân cả Q và R lên đưa R về gần nhiễu thật (mặc định đang khai báo thiếu), gate rộng hơn đủ ôm nhiễu không Gauss, Q lớn giúp vận tốc thích ứng nhanh hơn.
- Kết luận: HOTA và NIS đổi theo **thang tuyệt đối**, không chỉ theo tỉ lệ Q/R.

**Đối chiếu dự đoán:**

| | Nội dung | Kết quả |
|---|---|---|
| ✅ Đúng | Mặc định overconfident | NIS 2.657 > 2.4 |
| ✅ Đúng | r_scale lớn hơn giúp | chọn σR×3 |
| ❌ Sai | Tối ưu ở σa 2, σR×1–2 | Thực tế σa 4 · σR×3 (mép lưới) — phóng đại cả Q và R vẫn tăng HOTA |
| ❌ Sai | NIS ≈ 2 ở vùng tốt | Thực tế 0.52 (underconfident) — bộ chọn chỉ tối ưu HOTA, NIS thấp là tác dụng phụ của R lớn |

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Dùng nhiễu chọn ở A (sigma_a 4, r_scale 3), tôi đoán bậc Mahalanobis + Hungarian + ByteTrack 2 tầng cho HOTA eval cao nhất ở cả normal lẫn dense: gate Mahalanobis theo hình dạng P tách hai xe máy song song khi khoảng giữa chúng cỡ độ bất định, ByteTrack cứu detection điểm thấp sau xe buýt nên giảm FN và mất ID khi xe hiện lại. Greedy chỉ thua Hungarian ít vì sau gate mỗi track còn ít ứng viên; Euclid gate 2 m cố định nhầm nhiều hơn vì nhiễu LiDAR tăng theo khoảng cách; dense sẽ phóng đại khác biệt giữa ByteTrack và các bậc thấp hơn.

HOTA eval theo bậc (trung bình 4 seed; normal / dense):

| bậc | HOTA normal | IDF1 | IDSW | HOTA dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.579 | 0.669 | 7.5 | 0.532 |
| Mahalanobis · greedy · 1 tầng | 0.575 | 0.668 | 7.75 | 0.536 |
| Mahalanobis · Hungarian · 1 tầng | 0.571 | 0.661 | 9.25 | 0.525 |
| **+ ByteTrack 2 tầng** | **0.610** | **0.722** | **7.0** | **0.578** |
| Euclid 2 m · Hungarian · 2 tầng | 0.606 | 0.711 | 5.0 | 0.577 |

**Cặp chỉ khác một thành phần, tăng nhiều nhất: thêm ByteTrack 2 tầng.**

- 0.571 → 0.610 (**+0.039** normal); 0.525 → 0.578 (**+0.053** dense).
- Cơ chế: tầng hai dùng lại detection điểm thấp (bị che một phần, ví dụ xe sau xe buýt) mà tầng một bỏ qua → FN giảm mạnh (eval 1103.75 → 937.75) → track không đứt quãng → AssA, IDF1 tăng.

**Hungarian so với greedy: gần như bằng nhau.**

- Cặp "Mahalanobis · greedy → Hungarian": 0.575 → 0.571 (greedy còn cao hơn 0.004).
- Vì sao: sau gate, phần lớn track chỉ còn 0–1 ứng viên → hai thuật toán cho cùng cặp gán; khác biệt chỉ ở vài khung đông, nhỏ hơn nhiễu giữa các seed.

**`dense` không đổi kết luận:**

- ByteTrack vẫn cao nhất (0.578), khoảng cách tới bậc 1 tầng còn LỚN hơn (so với 0.525–0.536) — đúng dự đoán "dense phóng đại lợi ích ByteTrack".
- Mahalanobis vs Euclid gần như hoán đổi thứ hạng giữa hai mật độ (0.575 vs 0.579 normal; 0.536 vs 0.532 dense) — chênh nhỏ hơn nhiễu seed → trung thực mà nói là **tương đương khi R đã chỉnh**.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Dùng cấu hình B chọn, tôi đoán max_age dài (40) giữ track xuyên quãng ngắn bị xe buýt che nên giảm IDSW và nhóm gap_2_10, còn 7 s dừng của xe buýt (70 bước) vẫn dài hơn mọi max_age trong lưới nên xe sau xe buýt vẫn có thể đổi ID; max_age 3 xoá track sớm tăng FN và IDSW. n_init 1 mở track sớm giảm FN nhưng tăng FP do bóng ma và biển báo; n_init 5 an toàn hơn về FP. Tôi kỳ vọng bộ chọn ưu tiên n_init 1-3 với max_age 40.

Cấu hình chọn: **`n_init 1 · max_age 10`** — so với mặc định (n_init 3) ở eval:

| | HOTA | IDF1 | MOTA | FP | IDSW |
|---|---:|---:|---:|---:|---:|
| mặc định (n_init 3 · max_age 10) | 0.610 | 0.722 | 0.625 | 19.75 | 7.0 |
| **chọn (n_init 1 · max_age 10)** | **0.631** | **0.741** | **0.645** | **35.5** | **9.25** |

Đánh đổi:

- **n_init nhỏ** → mở ID ngay khung đầu → giảm FN (MOTA 0.625 → 0.645), đổi lại bóng ma/biển báo thành track thật hơn → **FP tăng gần gấp đôi** (+15.75), IDSW +2.25.
- **max_age dài thì dự đoán SAI**: max_age 40 (với n_init 1) HOTA tuning 0.585 ≈ 0.586 của max_age 10, nhưng **IDSW tăng gấp đôi (23.25 so với 11.5)** — track coast quá dài "ôm" nhầm detection của xe máy đang lượn ngang.
- Quãng che 7 s của xe buýt (≈ 70 bước) dài hơn mọi max_age trong lưới → xe sau xe buýt vẫn đổi ID (ví dụ diagnose: seed 401415, t = 13.3 s, xe buýt actor 1: ID 9 → 2 sau gap 122 bước).

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 401415 | 22 | 6 | 12 | 4 | 20 | 2 | 8 | 2 |
| 684457 | 4 | 1 | 3 | 0 | 4 | 0 | 2 | 0 |
| 174872 | 3 | 0 | 2 | 1 | 2 | 1 | 1 | 0 |
| 458840 | 27 | 12 | 7 | 8 | 26 | 1 | 13 | 13 |
| **tổng** | **56** | **19** | **24** | **13** | **52** | **4** | **24** | **15** |

**Loại đổi ID nhiều nhất: xe máy (52/56 sự kiện).**

- 24 sự kiện kèm cờ `pair_bikes` (hai xe máy song song), 24 rơi vào `gap_2_10` (mất dấu 2–10 bước).
- Cơ chế: hai xe máy sát nhau (cách > 1 m), độ bất định track cùng cỡ; một xe lượn mất phép đo vài khung rồi hiện lại → khoảng cách đến cả hai track gần như bằng nhau → gán nhầm.
- `after_occlusion` 15 sự kiện, tập trung ở seed 458840 (13) — xe máy bò qua phía xe buýt đang dừng.

**Ví dụ cụ thể (mở `results/view_tuning0_normal.html`):**

- **seed 458840, t = 0.8 s, xe máy actor 17: ID 2 → 9** (gap 1 bước, `pair_bike = True`) — cặp xe máy song song (actor 17 và 18) đổi ID cho nhau liên tục ở giây 0.8–4.3; ở thời điểm 0.8 s thấy hai box track màu tráo nhau.
- Ví dụ hai: seed 401415, t = 13.3 s, xe buýt actor 1: ID 9 → 2 sau gap 122 bước (quãng dừng đón khách).

**Tracker cần thêm gì để sửa (không cần cài đặt):**

- Trạng thái hiện tại `[px, py, vx, vy]` không phân biệt được hai xe máy sát nhau cùng hướng.
- Cần thêm: **đặc trưng riêng của từng vật** (chiều dài, bản LiDAR bên trong, hoặc descriptor ngoại hình như nhánh Robot) hoặc **hướng lượn (heading/yaw-rate)** — để gate phân biệt hai vật khi khoảng cách nhỏ hơn độ bất định.
- Thí nghiệm D dưới cho thấy chỉ siết ngưỡng gate là chưa đủ.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`):

> Giả thuyết: siết gate Mahalanobis từ 9.21 (chi2 99%) xuống 5.99 (chi2 95%) sẽ giảm đổi ID ở nhóm xe máy (pair_bikes, swap_0gap) vì A cho thấy bộ lọc underconfident (NIS 0.5, P phình to) làm gate 9.21 quá rộng: track xe máy này chấp nhận detection của xe máy sát bên. Đổi lại gate chặt có thể mất re-acquisition sau che dài (gap_11plus tăng) và giảm HOTA; đo trên tuning cả normal lẫn dense trước khi chốt.

- Thay đổi: một khóa chính `gate` — tệp `configs/my-gate599.json` = `{"gate": 5.99}` (C-chosen đã đủ điều kiện vòng đời nên không cần khóa phụ).

Các lần thử trên tuning (cùng một thay đổi chính, hai mức):

| nhãn | gate | HOTA tuning normal | HOTA tuning dense | IDSW tuning normal |
|---|---:|---:|---:|---:|
| C-chosen | 9.21 | 0.586 | 0.549 | 11.5 |
| gate-599 (chọn để `--final`) | 5.99 | 0.562 | 0.548 | 13.5 |
| gate-400 | 4.0 | 0.547 | 0.537 | 24.25 |

- Cả hai mức đều **kém hơn** C-chosen; gate 4.0 tệ hơn 5.99 rõ → chọn nhãn ít tệ nhất `gate-599` để đo eval một lần, kết luận trung thực.

Kết quả eval (chạy đúng một lần):

| | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|
| C-chosen | 0.631 | 0.596 | 9.25 |
| gate-599 | 0.620 | 0.574 | 11.0 |

**Kết luận: KHÔNG cải thiện** (HOTA −0.011 normal, −0.022 dense; IDSW 9.25 → 11.0 — đúng chiều lo ngại "mất re-acquisition" trong dự đoán).

- Cơ chế: gate chặt làm track xe máy vừa mất dấu vài khung **không ghép lại được với chính nó** (cặp đúng bị loại ở cả hai tầng) → track cũ chết/lạc → mở ID mới.
- Tức là: gate **không phải** nguyên nhân chính của swap — nguyên nhân là hai vật quá giống nhau trong không gian đo.
- NIS ≈ 0.5 (underconfident) là **triệu chứng** của nhiễu không Gauss + mô hình CV hạn chế, không phải bằng chứng "gate lỏng".
- Bài học: khi NIS < 2, hướng sửa đúng là **thêm thông tin phân biệt (ngoại hình)**, không phải siết ngưỡng.

## 7. Metric

Chỗ MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau — bảng D eval normal:

| | MOTA | HOTA | IDF1 | IDSW |
|---|---:|---:|---:|---:|
| C-chosen | 0.645 | **0.631** | **0.741** | **9.25** |
| gate-599 | **0.648** | 0.620 | 0.725 | 11.0 |

- gate-599 có **MOTA cao hơn** nhưng **HOTA và IDF1 thấp hơn**.
- Vì sao: MOTA = 1 − (FN + FP + IDSW)/GT — mỗi lần đổi ID chỉ trừ đúng 1, và chỉ xét ngưỡng IoU 0.5 → gate chặt vẫn "nuôi" được nhiều cặp ghép đạt ngưỡng thô (MOTP thậm chí nhích lên).
- HOTA quét α từ 0.05 tới 0.95 (AssA đo chất lượng nối ID ở mọi ngưỡng khắt khe), IDF1 ghép toàn cục mỗi vật một ID → phạt nặng track coast lạc và ghép nhầm — đúng hiện tượng IDSW 11.0 so với 9.25 và Frag tăng (403.5 so với 398.5 ở tuning) mà MOTA gần như không thấy.

# Nhánh phụ

Làm thêm nhánh Robot trong cùng fork, cùng MSSV `2A202603507`. `python -m pytest -q tests` (robot): **`27 passed in 2.11s`** (gồm bonus `reid_lookup`). Kết quả lấy từ `src/robot/results.json` và `src/robot/results/*.csv` (seed tuning [493246, 774276, 186467, 401842] · seed eval riêng theo MSSV).

## Bộ lọc · thí nghiệm A (Robot)

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.286 | 0.297 | 2.595 |
| **chọn** | **q 1.2 · r 0.03** | **0.318** | **0.324** | **4.526** |

- NIS của cấu hình chọn = 4.526, gần 4 (số chiều phép đo; khoảng nhất quán 3.2–4.8) → bộ lọc **vừa**.
- r 0.015 cho NIS 12.8–27.3 (overconfident) — đúng cơ chế jitter detector lớn hơn khai báo.

Ba ô **cùng tỉ lệ q/r = 20** — HOTA gần như bằng nhau, NIS khác hẳn:

| ô (q · r) | HOTA tuning | NIS_mean tuning |
|---|---:|---:|
| 0.3 · 0.015 | 0.303 | 27.3 |
| 0.6 · 0.03 | 0.304 | 7.1 |
| 1.2 · 0.06 | 0.304 | 1.9 |

- Giải thích: HOTA phụ thuộc **tỉ lệ** Q/R (hình dạng bộ lọc); NIS phụ thuộc độ khớp **tuyệt đối** của R với nhiễu detector thật (jitter tính bằng px, không theo h).
- Dự đoán đúng: tối ưu nằm đúng vùng q 0.6–1.2, r 0.03–0.06 như dự đoán (chọn mép q 1.2 · r 0.03).

## Liên kết · thí nghiệm B (Robot)

| bậc | HOTA normal | IDF1 | IDSW | HOTA dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.309 | 0.364 | 150 | 0.272 |
| IoU · Hungarian · 1 tầng | 0.308 | 0.364 | 149 | 0.271 |
| + ByteTrack 2 tầng | 0.324 | 0.376 | 149 | 0.281 |
| + ngoại hình (ReID) | 0.325 | 0.379 | 143 | 0.284 |
| **+ bù chuyển động camera (CMC)** | **0.399** | **0.427** | **80.75** | **0.350** |
| **+ ReID + CMC** | **0.404** | **0.432** | **73.25** | **0.358** |

**Cặp chỉ khác một thành phần, tăng nhiều nhất: thêm CMC.**

- "+ ByteTrack → + CMC": 0.324 → 0.399 (**+0.075**; dense +0.069); IDSW giảm gần một nửa (149 → 80.75).
- Cơ chế: robot quay làm cả ảnh trượt vài chục px mỗi khung → box dự đoán lệch khỏi người → IoU sập. CMC dời tâm box theo yaw odometry, sửa đúng cơ chế hệ thống này (`while_turning` chiếm 233/339 lần đổi ID trong diagnose).
- ReID đơn lẻ gần như không giúp (+0.001); trên nền CMC cộng thêm (+0.005).
- Hungarian vs greedy: 0.308 vs 0.309 — sau gate IoU mỗi track còn rất ít ứng viên, giống kết luận nhánh AV.
- `dense` không đổi kết luận: ReID + CMC vẫn cao nhất (0.358).

## Vòng đời · thí nghiệm C (Robot)

Chọn **`n_init 1 · max_age 30`** — so với mặc định (n_init 3) ở eval:

| | HOTA | IDF1 | MOTA | FP | IDSW |
|---|---:|---:|---:|---:|---:|
| mặc định (n_init 3 · max_age 30) | 0.404 | 0.432 | 0.656 | 5.0 | 73.25 |
| **chọn (n_init 1 · max_age 30)** | **0.419** | **0.435** | **0.698** | **11.25** | **83.5** |

- Đánh đổi giống AV: n_init 1 giảm FN nhưng tăng FP; max_age 60 không hơn max_age 30 (tuning 0.422 so với 0.425) — track coast khi robot quay dễ ôm nhầm người khác.

## Lỗi còn lại · diagnose (Robot)

Bảng `diagnose` (tuning, normal, tổng 4 seed): id_changes **339**.

| nhóm | số sự kiện | ý nghĩa |
|---|---:|---|
| swap_0gap | 22 | đổi ngay khi hai người cắt nhau |
| gap_2_29 | 157 | bị che ngắn |
| reentry_30plus | 160 | mất hơn 3 s — ra khỏi khung rồi quay lại |
| while_turning | 233 | xảy ra khi robot đang quay |
| lookalike | 35 | người mặc giống nhau |

- Nhóm nhiều nhất: **`while_turning` (233/339)** — robot quay là nguyên nhân chính; CMC giảm mạnh nhưng chưa hết.
- `reentry_30plus` 160 lần — người rời khung > 3 s (max_age 30) bị xoá track và mở ID mới.
- Ví dụ cụ thể trong `results/diagnose_tuning_events.csv`: **seed 493246, t = 8.5 s, person 4: ID 1 → 21** sau gap 46 khung (`turning = True`) — người rời khung lúc robot đang quay rồi hiện lại sau hơn 4 s (mở bằng `results/view_tuning0_normal.html`).
- Tracker cần thêm: re-ID dài hạn (thí nghiệm D dưới) cho reentry; và ước lượng chuyển động camera từ feature thay vì chỉ yaw, để giảm lệch trục dọc khi robot vừa quay vừa tiến.

## Thí nghiệm D (mở) · Robot

- Giả thuyết (chép `predictions.D.text`):

> Gia thuyet: bat reid_memory 60 (gallery nho dac trung EMA cua track confirmed da xoa trong 6 s) se giam nhom reentry_30plus (160/339 lan doi ID trong diagnose) vi max_age 30 chi giu track 3 s: nguoi roi khoi khung khi robot quay roi quay lai sau hon 3 s bi mo ID moi, reid_lookup tra lai ID cu khi 1-cos duoi 0.15. Canh bao lookalike (35 su kien): hai nguoi mac giong nhau co the bi nham nen IDSW co the tang; do ca HOTA, IDF1, IDSW tren tuning normal va dense truoc khi chot.

- Thay đổi: một khóa chính `reid_memory` (điều kiện `appearance: true` đã có sẵn trong cấu hình C-chosen nên không cần khóa phụ).

Các lần thử trên tuning:

| nhãn | reid_memory | HOTA tuning normal | HOTA tuning dense |
|---|---:|---:|---:|
| C-chosen | 0 (tắt) | 0.425 | 0.378 |
| reid-60 | 60 | 0.452 | 0.402 |
| **reid-150 (chọn để `--final`)** | **150** | **0.497** | **0.435** |

- Chọn `reid-150` vì cao nhất; gallery nhớ 15 s phủ được phần lớn quãng mất dấu reentry.

Kết quả eval (chạy đúng một lần):

| | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|
| C-chosen | 0.419 | 0.378 | 83.5 |
| **reid-150** | **0.492** | **0.437** | **61.0** |

**Kết luận: cải thiện rõ** (eval normal HOTA +0.073, IDF1 0.435 → 0.571, IDSW 83.5 → 61.0; dense +0.059).

- Cơ chế khớp diagnose: track confirmed bị xoá vẫn để lại đặc trưng EMA trong gallery 150 khung; khi người quay lại, `reid_lookup` trả ID cũ → không mở ID mới.
- Cảnh báo lookalike kiểm tra bằng số: FP eval normal **không đổi** (11.25 = 11.25), IDSW **giảm** → trên tổng thể không thấy dấu hiệu nhận nhầm hai người mặc giống gây hại; rủi ro vẫn còn ở từng sự kiện đơn lẻ (35 sự kiện lookalike trong diagnose).

## So sánh hai nhánh

| | AV | Robot |
|---|---|---|
| Cặp B tăng nhiều nhất | thêm ByteTrack 2 tầng | thêm CMC |
| HOTA eval normal | 0.571 → 0.610 (**+0.039**) | 0.324 → 0.399 (**+0.075**) |
| HOTA eval dense | 0.525 → 0.578 (**+0.053**) | 0.281 → 0.350 (**+0.069**) |
| Khó nhất của cảnh | xe bị che (xe buýt dừng 7 s che toàn làn) | camera quay (ảnh trượt vài chục px mỗi khung) |
| Vì sao thành phần đó thắng | detection vẫn có nhưng điểm thấp → ByteTrack **dùng lại thông tin có sẵn mà tầng một bỏ đi** (FN eval 1103.75 → 937.75) | box dự đoán lệch khỏi người → IoU sập → CMC **bổ sung thông tin từ ngoài ảnh** (yaw odometry), giảm cả FP lẫn IDSW (149 → 80.75) |
| Hungarian vs greedy | 0.571 / 0.575 — gần như bằng | 0.308 / 0.309 — gần như bằng |

- Kết luận chung: hai cảnh đòi hai loại thông tin khác nhau — **AV cần tận dụng detection yếu, Robot cần bù chuyển động nền**; còn Hungarian so với greedy gần như vô ứng viên ở cả hai cảnh vì gate đã lọc bớt ứng viên trước khi gán.
