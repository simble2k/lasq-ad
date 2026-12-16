# Giao thức so sánh: phát hiện bất thường công nghiệp với bộ nhớ thấp

Trạng thái: **khoá theo từng bản phát hành**. `scripts/build_colab.py` ghi dấu vân tay của mã và tệp này vào gói gửi đi; bộ chạy từ chối chạy Real-IAD nếu có gì thay đổi. Muốn đổi giao thức: sửa, dựng lại cả ba gói và chạy lại Real-IAD từ đầu.

## 1. Câu hỏi

Với cùng ảnh, cùng phép chia và cùng cách chấm, mô hình của nhóm (S2, 64 KiB mỗi lớp; B+, 256 KiB mỗi lớp) định vị lỗi tốt đến đâu so với các phương pháp tiết kiệm bộ nhớ hiện có, và bộ nhớ thật sự cần là bao nhiêu?

## 2. Dữ liệu

| Vai trò | Bộ dữ liệu | Phép chia | Ghi chú |
|---|---|---|---|
| Kiểm tra mù, bảng chính | **Real-IAD** (30 lớp) | một mô hình mỗi lớp, đủ 5 camera, mỗi ảnh chấm độc lập: 36.465 train, 114.585 test | Nhóm chưa từng dùng. Cùng tập ảnh mà Dinomaly, INP-Former, RAD, ADiT nạp |
| Phát triển, ablation, đối chiếu | **MVTec AD** (15) + **VisA** (12) | chính thức: 3.629/1.725 và 8.659/2.162 ảnh | **Không mù**: mô hình của nhóm đã được chọn trên hai bộ này |
| Phụ, rẻ hơn | Real-IAD camera C1 | `realiad_c1`, khoảng 1/5 số ảnh | Là "single-view" theo bài báo Real-IAD và LocalSubspaceAD. Không đặt chung cột với bảng chính |

Không dùng lại MPDD, LOCO, AD 2, BTAD, KolektorSDD2 làm kiểm tra mù vì nhóm đã xem kết quả trên các bộ này.

Giấy phép: cả ba bộ đều cho phép nghiên cứu phi thương mại. Real-IAD (CC BY-NC-SA 4.0) yêu cầu chấp nhận điều khoản.

## 3. Phương pháp

| Nhóm | Phương pháp | Chạy trên Real-IAD |
|---|---|---|
| **Của nhóm** | S2@64 KiB, B+@256 KiB | có |
| **A. Không huấn luyện, lưu tham chiếu theo lớp** | PatchCore-Lite, PaDiM-Lite, PatchCore-Edge, PaDiM-Edge, PatchCore WRN50 1%, SubspaceAD-G, LocalSubspaceAD-B (nhóm tự cài lại, bài báo chưa có mã), AnomalyDINO-S | có |
| | ProCon, RAD | trích số công bố (mục 3.1); chạy thêm nếu đủ giờ GPU cho cả 30 lớp |
| **B. Mạng nhỏ, huấn luyện theo lớp** | STFPM-MobileNetV2 | có |
| | EfficientAD-S, TinyGLASS | ngoài gói Colab: một lớp có thể dài hơn phiên miễn phí 4 giờ (EfficientAD-S khoảng 4,5 giờ trên T4). Chạy trên một máy riêng cho đủ mọi lớp |
| | EfficientAD-M | trích số công bố (mục 3.1) |
| | SuperSimpleNet | không chạy: batch 32 của bài báo cần hơn 15 GB VRAM |
| **B\*. Mạng nhỏ, tiền huấn luyện bằng lỗi có nhãn** | ADiT-Small, ADiT-Base | trích số công bố (mục 3.1), **báo cáo tách riêng**; chạy thêm nếu đủ giờ GPU cho cả 30 lớp |
| **C. Mốc độ chính xác** | Dinomaly-B | trích số công bố (mục 3.1) |
| | INP-Former-B | trích số công bố (mục 3.1) |

ADiT tách riêng vì trọng số của nó đã học từ ảnh lỗi có nhãn, gồm cả Real-IAD Variety, trong khi mọi phương pháp khác chỉ thấy ảnh bình thường.

### 3.1. Số công bố được trích trên Real-IAD

Một mô hình mỗi lớp, đủ 5 camera, trung bình 30 lớp. Để ở **bảng riêng**, ghi "theo bài báo gốc", vì khung ảnh và cách chạy có thể khác bộ chạy này (ProCon và RAD gốc có cắt giữa).

| Phương pháp | I-AUROC | P-AP | AUPRO@0.30 | Nguồn |
|---|---|---|---|---|
| ProCon | 93,2 | 49,4 | 97,2 | arXiv 2607.04894 |
| RAD | 92,1 | 52,5 | 96,5 | bài báo RAD |
| INP-Former | 92,1 | 48,1 | 95,6 | bài báo INP-Former |
| Dinomaly | 92,0 | không có | 95,1 | arXiv 2405.14325 |
| EfficientAD-M | 90,3 | 15,3 | 87,7 | bảng trong arXiv 2612.12232 |
| ADiT-Base | 89,5 | 51,9 | 95,9 | arXiv 2612.12232 |
| ADiT-Small | 89,4 | 48,8 | 95,8 | arXiv 2612.12232 |

Với các phương pháp chỉ trích số: so theo I-AUROC, P-AP và AUPRO@0.30; không kiểm định ghép cặp và không kết luận hơn kém theo AUPRO@0.05. Danh sách này được chốt ngày 2026-12-12, trước khi nhóm xem kết quả Real-IAD nào.

## 4. Quy tắc công bằng

1. Không ảnh test nào đi vào huấn luyện, chọn epoch hay chuẩn hoá. Phương pháp cần tập kiểm định thì lấy từ ảnh train bình thường (EfficientAD: 10%).
2. Dùng epoch cuối, không chọn checkpoint theo test. TinyGLASS bản gốc chọn checkpoint theo tập test khi không đặt `val_split_ratio`, nên số công bố của họ cao hơn cách chạy này là bình thường.
3. Bảng chính dùng **toàn khung ảnh** cho mọi phương pháp (`--frame full`). Cắt giữa làm mất một phần vùng lỗi. `--frame native` chỉ để đối chiếu với bài báo.
4. Siêu tham số lấy theo bài báo hoặc mã gốc, không chỉnh trên Real-IAD. Mọi sai khác được ghi trong trường `deviations` của từng tệp kết quả.
5. Điểm của một ảnh không được phụ thuộc ảnh khác cùng batch. Bộ chạy tự kiểm tra (`batch_dependence_max_rel_diff`).
6. Việc chạy chia cho ba người **theo lớp** (`harness/parts.py`): mỗi người chạy mọi phương pháp trên phần lớp của mình, nên khác biệt GPU giữa ba người không ưu ái phương pháp nào. Mọi người cùng dùng GPU T4 (bản Colab miễn phí có sẵn) và cùng kiểm tra mốc trên `bottle`.
7. Lượt lỗi hoặc hết bộ nhớ được ghi lại và báo cáo, không bỏ qua. Trung bình chỉ tính khi đủ mọi lớp.

## 5. Độ đo

- **Chính: AUPRO@0.05**, chấm ở 256 × 256.
- Phụ: AUPRO@0.30 và pixel AP (để so với bài báo), pixel AUROC/F1max, image AUROC/AP/F1max.
- **Bộ nhớ, luôn báo cáo đủ ba cột:** phần dùng chung (mạng đóng băng), phần mỗi lớp, và tổng cho N lớp = chung + N × mỗi lớp.
- Độ trễ chỉ báo cáo khi đo trên cùng máy, batch 1, không lẫn thời gian đọc ảnh. Trường `predict_s_per_image_incl_io` chỉ để ước tính giờ chạy.

## 6. Thống kê

- So sánh chính, định trước: **S2@64 KiB với từng phương pháp nhóm A và B được chạy đủ 30 lớp** trên Real-IAD, theo AUPRO@0.05.
- Đơn vị độc lập là **lớp** (30 cặp): bootstrap 10.000 lần trên lớp, Wilcoxon ghép cặp, hiệu chỉnh Holm, biên tương đương ±0,5 điểm (`harness/compare.py`).
- Không coi 5 ảnh của cùng một vật là độc lập. Bootstrap theo ảnh phải lấy mẫu lại theo vật.
- Phương pháp có ngẫu nhiên chạy 3 seed (0, 1, 2) nếu đủ giờ GPU, tính trung bình seed trong từng lớp trước. S2 và B+ không cần nhiều seed khi dùng đủ ảnh train.

## 7. Ablation (chỉ MVTec AD + VisA)

Chạy bằng `python -m harness.ablate`. Đặc trưng chỉ trích một lần cho mọi cấu hình.

| Nhóm | Cấu hình | Trả lời |
|---|---|---|
| A. Lượng tử hoá | có và không GPTQ | GPTQ đóng góp bao nhiêu |
| B. Phép xoay | có và không DCT, kèm ô chéo với A | hai thành phần bổ sung hay trùng nhau |
| C. Phía không gian con | thích nghi, luôn top, luôn minor | có cần chọn theo lớp |
| D. Tỉ lệ ảnh | 392, 784, 392 + 784 ở cùng 64 KiB | lợi ích đa tỉ lệ khi cùng ngân sách |
| E. Ngân sách | 16, 32, 64, 128 KiB, không giới hạn | đường đánh đổi bộ nhớ và chất lượng |
| F. Mốc | fp16 không nén; INT8 256 KiB | mất bao nhiêu do nén |

Nhóm đã có sẵn các ablation sau trong `sc203_bplus/results`, không cần chạy lại: backbone S/14, WRN50 và CLIP; nhóm block; số ảnh train; τ; γ; thứ tự GPTQ; hậu xử lý.

## 8. Giới hạn đã biết

- Các ảnh train: kết quả Dev cũ của nhóm dùng 80% ảnh train. Giao thức này dùng đủ 100%, nên số sẽ khác nhẹ. Với cùng 80% ảnh, bộ chạy khớp kết quả cũ trong 0,1 điểm ở `bottle`; ở `screw`, S2 lệch 0,6 điểm AUPRO@0.05 và 1,5 điểm I-AUROC, chưa rõ nguyên nhân.
- PatchCore-Lite: mã phát hành tìm kiếm thô bằng khoảng cách giữa **chỉ số** mã PQ, khác công thức trong bài báo. Có cả hai biến thể; bản theo công thức dùng cho Real-IAD, bản theo mã chỉ chạy trên dữ liệu phát triển.
- moviad chuẩn hoá min-max bản đồ lỗi theo từng batch, làm điểm phụ thuộc ảnh cùng batch. Bộ chạy tắt bước này.
- RAD, ProCon và PatchCore ghi đặc trưng train ra đĩa trong lúc dựng để vừa RAM/VRAM của T4. Giá trị giữ nguyên; trên `bottle` mọi độ đo trùng với bản cũ.
- Điểm pixel được chấm theo khối, trùng với mã chấm của nhóm (`tests/test_evaluate.py`).
- PatchCore-Lite lệch khoảng 2 điểm AUPRO@0.05 giữa T4 và RTX 5070 trên `bottle` (64,57 và 66,46); S2 lệch 0,2 điểm, ADiT-Small trùng.
- RAD trên Real-IAD giữ ngân hàng ở fp16 thay vì fp32 để vừa bộ nhớ.
- PatchCore-Lite bản theo mã phát hành có điểm đổi tới 5% khi đổi batch trên `cable`, có thể do nhiều mã PQ cách đều nhau.
- ProCon và Dinomaly2 không kèm giấy phép. RAD chỉ cho dùng phi thương mại. Không phân phối lại mã của họ.
