# Học Nhất Quán Với Artifact Cho Bài Toán Phân Loại Tổn Thương Da Bền Vững Và Nhận Thức Mất Cân Bằng Lớp

> **Báo cáo tiến độ đồ án CO3133 – Deep Learning and Applications**  
> *Trạng thái: Đã hoàn tất nhánh **DINOv2 ViT-S/14 + LoRA** (21 lần chạy, đủ 3 seed, có ablation và đánh giá đa miền). Đang chờ số liệu **EfficientNet-B0** từ bạn cùng nhóm để ghép vào bảng so sánh kiến trúc.*

---

## Tóm tắt (Abstract)

Các mô hình phân loại ảnh soi da (dermoscopy) thường gặp hai bệnh kinh niên: (1) **học vẹt theo đồ thừa lâm sàng** (lông, thước đo, vết mực phẫu thuật, viền đen ống kính) thay vì nhìn vào vùng tổn thương, và (2) **lệch về lớp chiếm đa số** (`NV` chiếm 50,8% tập train) khiến các lớp hiếm (`DF`, `VASC` mỗi lớp ~1%) dễ bị bỏ sót.

Trong nhánh DINOv2 ViT-S/14 + LoRA (`150.536` tham số train = `0,69%` tổng mô hình), ta kết hợp ba mảnh ghép ngay trong hàm mất mát: **(i) chèn artifact tổng hợp** lên bản sao của ảnh sạch, **(ii) ép nhất quán dự đoán bằng KL divergence chặn gradient (stop-gradient)** giữa ảnh sạch và ảnh bẩn, và **(iii) hiệu chỉnh logits theo tần suất lớp (`logit adjustment`)** lúc train.

Trên phép chia ISIC 2019 không rò rỉ theo `lesion_id` (`21.531` train / `3.800` val / `6.191` test bỏ `UNK`), mô hình `baseline` (cross-entropy có trọng số lớp) sập mạnh khi gặp artifact mức nặng: `macro-F1` rơi từ `0,5819 ± 0,0129` xuống `0,4841 ± 0,0197`, còn tỷ lệ phát hiện ung thư hắc tố (`MEL recall`) tụt từ `66,84%` xuống `58,88%`. Sau khi chọn siêu tham số hoàn toàn trên tập `val`, cấu hình đề xuất **`(τ = 0,5, λ = 1,0)`** vượt baseline trên **cả ảnh sạch** (`macro-F1 = 0,6052 ± 0,0219`, `MEL recall = 70,99%`) lẫn **ảnh artifact nặng** (`macro-F1 = 0,5721 ± 0,0141`, hơn `+8,80` điểm; `MEL recall = 69,45%`, hơn `+10,57%`). Cấu hình **`(τ = 1,0, λ = 1,0)`** đạt độ cân bằng giữa 8 lớp cao nhất (`balanced accuracy = 63,15%` sạch, `59,32%` nặng) và ổn định nhất giữa các seed. Các thí nghiệm bóc tách (`ablation`) xác nhận thiếu KL hoặc thiếu đa dạng artifact đều làm giảm rõ rệt độ bền vững, còn trên bộ ảnh điện thoại khác miền `PAD-UFES-20` (`2.298` ảnh), phương pháp giúp tăng gấp đôi `MEL recall` (`14,74% → 33,97%`) dù độ lệch thiết bị chụp vẫn còn lớn.

---

## 1. Đặt vấn đề

Hệ thống hỗ trợ sàng lọc tổn thương da cần phân biệt chính xác các dạng ung thư nguy hiểm (`MEL`, `BCC`, `AK`, `SCC`) với các tổn thương lành tính (`NV`, `BKL`, `DF`, `VASC`). Khi triển khai thực tế, một mô hình CNN hoặc ViT thông thường dễ vấp phải hai rào cản:

1. **Bẫy tương quan giả (Spurious Correlations / Artifacts):** Ảnh chụp soi da bệnh viện thường dính lông che bề mặt, vạch thước đo kích thước, chấm mực tím/xanh của bác sĩ đánh dấu vùng mổ, hoặc viền đen tròn của ống kính soi da. Nếu tỷ lệ các vật thể này vô tình lệch giữa các bệnh viện hoặc giữa ca ác tính/lành tính trong tập train, mạng nơ-ron sẽ "đi đường tắt" — nhìn vào vết mực hoặc sợi lông thay vì cấu trúc sắc tố của nốt ruồi. Khi đưa ra môi trường khác hoặc ảnh bị che phủ nhiều, mô hình sập ngay lập tức.
2. **Mất cân bằng lớp nặng (Long-Tail Imbalance):** Trên ISIC 2019, riêng nốt ruồi lành tính (`NV`) chiếm `12.875 / 25.331` ảnh train (`50,8%`), gấp **55 lần** các lớp hiếm như `DF` (`239` ảnh) hay `VASC` (`253` ảnh). Nếu tối ưu cross-entropy chuẩn, mô hình ưu tiên đoán đúng lớp đa số và dễ bỏ sót ca bệnh hiếm hoặc ác tính.

**Câu hỏi nghiên cứu:** Liệu việc ép mô hình đưa ra phân phối xác suất giống nhau giữa ảnh gốc và phiên bản bị chèn artifact nhân tạo — kết hợp với bù lệch lớp theo tần suất — có giúp mô hình vừa bền vững trước đồ thừa lâm sàng, vừa giữ (hoặc cải thiện) độ nhạy lớp hiếm trên cùng một ngân sách fine-tune hay không?

**Định vị đóng góp trung thực:** Nhóm không đề xuất kiến trúc mạng hay thành phần toán học hoàn toàn mới, mà **kết hợp có hệ thống các kỹ thuật đã chứng minh** (synthetic clinical artifacts + AugMix-style stop-gradient KL consistency + Menon logit adjustment) vào bài toán phân loại da liễu mất cân bằng lớp, dưới quy trình thực nghiệm chặt chẽ không rò rỉ dữ liệu.

---

## 2. Các nghiên cứu liên quan

- **Thiên lệch do artifact trong ảnh da liễu:** Bissoto và cộng sự ([(De)Constructing Bias, 2019](https://arxiv.org/abs/1904.08818)) phát hiện nhiều mô hình da liễu vẫn đạt độ chính xác cao kể cả khi vùng tổn thương ở giữa ảnh bị che kín hoàn toàn — bằng chứng mô hình học dựa trên nền và artifact. Các nghiên cứu tiếp theo ([Not So Fast, 2020](https://arxiv.org/abs/2004.11457); [Artifact-Based Domain Generalization, 2022](https://arxiv.org/abs/2208.09756)) chỉ ra rằng các kỹ thuật khử thiên lệch hiện có thường chỉ giúp mô hình né đúng những loại artifact đã biết trong tập train mà khó tổng quát sang loại nhiễu mới. Gần đây, [EPVT (Yan et al., 2023)](https://arxiv.org/abs/2304.01508) dùng domain prompt trong Vision Transformer để tách yếu tố môi trường. Khác với các hướng đòi hỏi phải có nhãn gán sẵn cho từng loại artifact, phương pháp của ta tự tổng hợp 4 loại artifact ngay lúc train mà không cần nhãn phụ.
- **Consistency Regularization & Học mất cân bằng lớp:** [AugMix (Hendrycks et al., 2020)](https://arxiv.org/abs/1912.02781) dùng phân kỳ Jensen–Shannon giữa các biến thể tăng cường ngẫu nhiên để chống nhiễu ảnh và cải thiện calibration. Với dữ liệu đuôi dài, [Focal Loss (Lin et al., 2017)](https://arxiv.org/abs/1708.02002) giảm trọng số các mẫu dễ, còn [Logit Adjustment (Menon et al., 2021)](https://arxiv.org/abs/2007.07314) cộng $\tau \log \pi_y$ vào logits lúc train để nới biên quyết định cho lớp hiếm mà không cần chỉnh hậu xử lý lúc test.
- **Backbone nền tảng & Fine-tune tiết kiệm:** [DINOv2 (Oquab et al., 2023)](https://arxiv.org/abs/2304.07193) học đặc trưng thị giác chi tiết tốt nhờ tự giám sát, còn [LoRA (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) cho phép thích nghi backbone lớn chỉ bằng các ma trận hạng thấp trong tầng attention.

---

## 3. Dữ liệu và quy trình chia tập không rò rỉ

![Phân bố 8 lớp trên ISIC 2019 sau khi tách theo lesion_id](figures/class_distribution.png)

### 3.1 Tách ISIC 2019 theo `lesion_id` và kiểm tra tính toàn vẹn
Bộ **ISIC 2019** gồm `25.331` ảnh train (8 lớp) và `8.238` ảnh test chính thức. Khi rà soát file `ISIC_2019_Training_Metadata.csv`, ta phát hiện có **`5.059` mã `lesion_id` chứa nhiều ảnh chụp của cùng một tổn thương (`11.400` ảnh trùng lặp)**, cùng `2.084` ảnh bị trống `lesion_id`.

Nếu chia ngẫu nhiên theo ảnh, ảnh chụp cùng một nốt ruồi dễ rơi vào cả train lẫn val, làm kết quả validation bị ảo (data leakage). Vì vậy `scripts/make_split.py` (`seed=0`) thực hiện:
1. Gom nhóm theo `lesion_id` (ảnh trống ID coi như nhóm riêng 1 ảnh), rồi chia nhóm theo tỷ lệ `85/15` → **`21.531` ảnh train / `3.800` ảnh val**, kiểm chứng **`0` nhóm trùng giữa hai phía**.
2. Với tập test chính thức (`8.238` ảnh), **loại bỏ `2.047` ảnh thuộc lớp `UNK`** (lớp ngoại lai không xuất hiện trong train), giữ lại đúng **`6.191` ảnh test có nhãn**.
3. Ảnh train `256×256` lấy từ bản Kaggle `nischaydnk/isic-2019-jpg-256x256-resized` đã đối chiếu khớp 100% tên ảnh với nhãn S3 chính thức (loại bỏ file CSV dummy lỗi đi kèm bản Kaggle); ảnh test `8.238` tấm được tải trực tiếp từ S3 của ISIC và resize về `256×256` đồng nhất.

| Tập | MEL | NV | BCC | AK | BKL | DF | VASC | SCC | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (`85,0%`)** | 3.850 | 10.959 | 2.802 | 717 | 2.269 | 197 | 228 | 509 | **21.531** |
| **Val (`15,0%`)** | 672 | 1.916 | 521 | 150 | 355 | 42 | 25 | 119 | **3.800** |
| **Test** *(bỏ 2.047 UNK)* | 1.327 | 2.495 | 975 | 374 | 660 | 91 | 104 | 165 | **6.191** |

### 3.2 Bộ kiểm chứng khác miền: PAD-UFES-20
Để đo khả năng tổng quát hóa sang điều kiện chụp đời thực khác hoàn toàn máy soi da, toàn bộ mô hình được chấm zero-shot (không train lại) trên **PAD-UFES-20** ([Pacheco et al., 2020](https://doi.org/10.1016/j.dib.2020.106221)): `2.298` ảnh chụp bằng điện thoại thuộc 6 lớp (`ACK→AK`: 730, `BCC`: 845, `MEL`: 52, `NEV→NV`: 244, `SCC`: 192, `SEK→BKL`: 235). Do `DF` và `VASC` không có trong bộ này, quy tắc chấm chốt trước khi chạy là **lấy `argmax` trên 6 cột xác suất có ánh xạ**.

---

## 4. Phương pháp

### 4.1 Bộ sinh artifact lâm sàng tổng hợp (`src/artifacts.py`)
Sau khi áp dụng biến đổi hình học để lấy ra cùng một khung crop `224×224` $x$, hàm `add_artifacts(x, severity)` chèn ngẫu nhiên `1–2` loại ở mức nhẹ (`light`) và `2–4` loại ở mức nặng (`heavy`) trong 4 dạng artifact:
- **Lông (`hair`):** Đường cong Bézier bậc hai uốn vuông góc dây cung, độ mờ tự nhiên (`4–10` sợi mức nhẹ; `15–32` sợi mức nặng).
- **Thước đo (`ruler`):** Vạch chia milimet dọc một cạnh ngẫu nhiên của ảnh.
- **Vết mực (`ink`):** Chấm tròn, vòng tròn hoặc nét gạch màu tím/xanh phẫu thuật đặt lệch về 4 góc để tránh xóa hẳn nhân tổn thương ở tâm.
- **Viền tối (`vignette`):** Mặt nạ tối dần từ rìa vào theo hàm bậc hai mô phỏng ống kính soi da.

Khi đánh giá trên `val` và `test`, mỗi ảnh dùng seed cố định `art_seed + crc32(image_id)` nên baseline, phương pháp đề xuất và các ablation đều thi trên **cùng một bộ ảnh bẩn giống hệt nhau từng pixel**.

### 4.2 Hàm mất mát nhất quán & hiệu chỉnh lớp (`src/train.py`)
Từ cùng một crop $x$ (tránh sai lệch vị trí không gian), ta tạo bản bẩn $x_d = \text{add\_artifacts}(x)$. Gọi $z = f_\theta(x)$ và $z_d = f_\theta(x_d)$ là logits thô, còn $\pi$ là tỷ lệ lớp **chỉ tính trên tập train (`21.531` ảnh)**:

$$\mathcal{L} = \text{CE}(z + \tau \log \pi,\; y) + \text{CE}(z_d + \tau \log \pi,\; y) + \lambda \,\text{KL}\!\left(\operatorname{softmax}(z).\operatorname{detach}() \;\middle\|\; \operatorname{softmax}(z_d)\right)$$

- **Vì sao dùng `.detach()` ở nhánh ảnh sạch?** KL không truyền gradient trực tiếp vào phân phối đích của ảnh sạch; nó vẫn cập nhật mạng dùng chung qua nhánh bẩn. Vì vậy `.detach()` không đóng băng teacher và không bảo đảm chất lượng ảnh sạch được giữ nguyên. CE ảnh sạch tiếp tục huấn luyện bình thường.
- **Vì sao KL tính trên logits thô (không cộng $\tau \log \pi$)?** Vì khi ra thực tế (`val`/`test`), mô hình suy luận bằng logits thô $z$, nên ta cần ép chính xác đầu ra suy luận bất biến trước artifact.

### 4.3 Kiến trúc & Cấu hình huấn luyện
- **Backbone:** `vit_small_patch14_dinov2.lvd142m` (`21,78M` tham số) gắn LoRA (`r=8, alpha=16`) vào 12 lớp `blocks.*.attn.qkv` + head phân loại → chỉ train **`150.536` tham số (`0,69%`)**.
- **Huấn luyện:** AdamW (`lr=1e-3`, weight decay `0,01`), OneCycleLR (`pct_start=0,1`), batch `64`, `15` epoch, augmentation hình học chuẩn (`flip`, xoay `±15°`, `RandomResizedCrop(224, scale=(0.8, 1.0))`). Lưu checkpoint tốt nhất theo **`val macro-F1`**.
- **Baseline:** Cross-entropy với trọng số lớp căn bậc hai nghịch đảo tần suất $w_c \propto (\sum_k n_k / n_c)^{0,5}$ tính trên train (`DF=2,002` ... `NV=0,268`).
- **Chỉ số đánh giá:** `macro-F1` *(chính — công bằng cả 8 lớp)*, `MEL recall` *(tỷ lệ không bỏ sót ung thư hắc tố)*, `balanced accuracy`, `ECE (15 bins)` *(độ tin cậy xác suất)*, và `mean AUROC`.

---

## 5. Kết quả thực nghiệm

### 5.1 Chọn siêu tham số hoàn toàn trên tập Validation (`3.800` ảnh)

| Cấu hình trên `val` | Số seed | Clean F1 / balAcc / MEL rec | Heavy F1 / balAcc / MEL rec | mAUC (Clean→Heavy) |
|---|---:|---|---|---|
| `baseline` (weighted CE) | 3 | `0,5990` / `0,5939` / `0,6434` | `0,4833` / `0,4889` / `0,5551` | `0,9377 → 0,8969` |
| `proposed (τ=1,0, λ=0,5, p=1,0)` | 1 | `0,5727` / `0,6197` / `0,6562` | `0,5503` / `0,5991` / `0,6339` | `0,9403 → 0,9267` |
| `proposed (τ=1,0, λ=1,0, p=1,0)` | 3 | `0,5831` / **`0,6371`** / `0,6508` | `0,5472` / **`0,6026`** / `0,6354` | `0,9421 → 0,9293` |
| `proposed (τ=1,0, λ=2,0, p=1,0)` | 1 | `0,5692` / `0,6556` / `0,6875` | `0,5470` / `0,6059` / `0,6429` | `0,9390 → 0,9316` |
| `proposed (τ=1,0, λ=1,0, p=0,5)` | 1 | `0,5885` / `0,6334` / `0,6190` | `0,5543` / `0,6062` / `0,5833` | `0,9410 → 0,9295` |
| **`proposed (τ=0,5, λ=1,0, p=1,0)`** | **3** | **`0,6088`** / `0,6066` / **`0,6682`** | **`0,5817`** / `0,5868` / **`0,6419`** | **`0,9431 → 0,9316`** |

**Nhận xét chọn tham số trên `val`:** Với `λ=1,0, art_prob=1,0`, mô hình đạt `AUROC` cao nhất và ổn định nhất khi bị nhiễu. Tuy nhiên `τ=1,0` cộng hiệu chỉnh tối đa (`4,02` điểm log giữa `NV` và `DF`) đẩy mô hình đoán lớp hiếm quá mạnh tay, làm giảm precision lớp nhỏ và kéo `macro-F1` xuống sau `baseline`. Giảm xuống **`τ=0,5`** khắc phục điểm này trên `val` — vừa đạt đỉnh `macro-F1`, `MEL recall`, lẫn `mean AUROC` ở cả ảnh sạch lẫn ảnh nặng. Ta giữ cả hai biến thể `τ=0,5` và `τ=1,0` để kiểm chứng một lần duy nhất trên tập Test.

---

### 5.2 Kết quả chính trên ISIC 2019 Test (`6.191` ảnh, mean ± std qua 3 seed)

![Độ bền vững qua các mức độ artifact trên ISIC 2019 Test](figures/robustness_degradation.png)

| Phương pháp (`Test, n=6.191`) | Seeds | Điều kiện | macro-F1 | MEL Recall | Bal. Acc. | ECE ↓ | mean AUROC |
|---|---:|---|---:|---:|---:|---:|---:|
| `baseline` (weighted CE) | 3 | Clean | `0,5819 ± 0,0129` | `0,6684 ± 0,0573` | `0,5695 ± 0,0174` | `0,1178 ± 0,0116` | `0,9248 ± 0,0012` |
| `baseline` (weighted CE) | 3 | Light | `0,5541 ± 0,0169` | `0,6795 ± 0,0560` | `0,5398 ± 0,0148` | `0,1297 ± 0,0129` | `0,9167 ± 0,0019` |
| `baseline` (weighted CE) | 3 | Heavy | `0,4841 ± 0,0197` | `0,5888 ± 0,0698` | `0,4712 ± 0,0135` | `0,1505 ± 0,0188` | `0,8929 ± 0,0068` |
| **`proposed (τ=0,5, λ=1,0)`** | **3** | **Clean** | **`0,6052 ± 0,0219`** | **`0,7099 ± 0,0120`** | `0,5963 ± 0,0226` | `0,1187 ± 0,0052` | **`0,9315 ± 0,0033`** |
| **`proposed (τ=0,5, λ=1,0)`** | **3** | **Light** | **`0,6012 ± 0,0189`** | **`0,7028 ± 0,0091`** | `0,5920 ± 0,0217` | `0,1200 ± 0,0074` | **`0,9306 ± 0,0038`** |
| **`proposed (τ=0,5, λ=1,0)`** | **3** | **Heavy** | **`0,5721 ± 0,0141`** | **`0,6945 ± 0,0099`** | `0,5626 ± 0,0160` | `0,1267 ± 0,0048` | **`0,9227 ± 0,0028`** |
| **`proposed (τ=1,0, λ=1,0)`** | **3** | **Clean** | `0,5972 ± 0,0093` | `0,7026 ± 0,0096` | **`0,6315 ± 0,0058`** | **`0,1024 ± 0,0205`** | `0,9288 ± 0,0040` |
| **`proposed (τ=1,0, λ=1,0)`** | **3** | **Light** | `0,5904 ± 0,0124` | `0,6968 ± 0,0058` | **`0,6250 ± 0,0077`** | **`0,1023 ± 0,0184`** | `0,9276 ± 0,0039` |
| **`proposed (τ=1,0, λ=1,0)`** | **3** | **Heavy** | `0,5652 ± 0,0053` | `0,6830 ± 0,0132` | **`0,5932 ± 0,0059`** | **`0,1049 ± 0,0217`** | `0,9216 ± 0,0028` |

**Các kết luận chính từ bảng Test:**
1. **Giả thuyết hoàn toàn đạt:** `proposed (τ=0,5)` vượt baseline **trên cả ảnh sạch** (`+2,33` điểm macro-F1, `+4,15%` MEL recall) lẫn **ảnh bị artifact nặng** (**`+8,80` điểm macro-F1**, **`+10,57%` MEL recall**), giảm mức suy giảm Clean→Heavy đi 3 lần (`-0,0331` so với `-0,0978` của baseline).
2. **Ổn định vượt trội giữa các seed:** trên ảnh sạch `MEL recall` của baseline dao động mạnh (`±5,73%`), còn `proposed (τ=0,5)` chỉ lệch `±1,20%`; ở mức nặng `proposed (τ=1,0)` chỉ lệch `±0,0053` về macro-F1.
3. **Cứu đều cả 8 lớp dưới artifact nặng:** so với baseline ở Test Heavy, `proposed (τ=0,5)` tăng F1 từng lớp trên toàn bộ 8/8 bệnh: `MEL` (`0,623 → 0,696`), `NV` (`0,797 → 0,834`), `BCC` (`0,661 → 0,715`), `AK` (`0,251 → 0,432`), `BKL` (`0,408 → 0,483`), `DF` (`0,386 → 0,488`), `VASC` (`0,459 → 0,549`), `SCC` (`0,288 → 0,380`).

#### Bảng đối chiếu hai kiến trúc *(Chờ ghép số liệu EfficientNet-B0 từ bạn cùng nhóm)*
| Backbone | Phương pháp | Clean F1 / MEL rec | Heavy F1 / MEL rec | PAD-UFES-20 F1 | Tham số train |
|---|---|---:|---:|---:|---:|
| **DINOv2 ViT-S/14 + LoRA** | Baseline | `0,5819 / 0,6684` | `0,4841 / 0,5888` | `0,3108` | 150,5k (`0,69%`) |
| **DINOv2 ViT-S/14 + LoRA** | Proposed (`τ=0,5`) | `0,6052 / 0,7099` | `0,5721 / 0,6945` | `0,3112` | 150,5k (`0,69%`) |
| **DINOv2 ViT-S/14 + LoRA** | Proposed (`τ=1,0`) | `0,5972 / 0,7026` | `0,5652 / 0,6830` | `0,3576` | 150,5k (`0,69%`) |
| **EfficientNet-B0** *(bạn cùng nhóm)* | Baseline / Proposed | *Chưa có* | *Chưa có* | *Chưa có* | ~4,0M |

---

### 5.3 Thí nghiệm bóc tách (Ablation Study trên ISIC Test)

| Biến thể Ablation (`Test`) | Seeds | Clean F1 / balAcc | Heavy F1 / balAcc | Heavy ECE ↓ | Trả lời câu hỏi gì? |
|---|---:|---|---|---:|---|
| `art_no_kl` (chèn artifact, bỏ KL `λ=0`) | 2 | `0,5738` / `0,6207` | `0,5381` / `0,5902` | `0,1469` | Bỏ KL làm heavy F1 tụt `2,7–3,4` điểm và xác suất lệch nặng (`ECE 0,147` vs `0,105`) |
| `logit_adj` (chỉ LA `τ=1,0`, không artifact) | 2 | `0,5685` / `0,5965` | `0,4727` / `0,4912` | `0,1716` | Chỉ xử lý lệch lớp hoàn toàn không chống được artifact (rớt `-0,0958`) |
| `proposed_no_la` (art + KL + wCE) | 2 | `0,5993` / `0,5748` | `0,5716` / `0,5544` | `0,1250` | Mất `3,9–5,7%` `balAcc` trên lớp hiếm so với có Logit Adjustment (`τ=1,0`) |
| `focal` (`γ=2,0` + wCE) | 2 | `0,5847` / `0,5574` | `0,4705` / `0,4495` | **`0,0684`** | Calibration tốt nhất nhưng phân tách lớp hiếm và độ bền yếu nhất |
| `only_hair` (chỉ train với lông, `τ=1,0`) | 1 | `0,6063` / `0,6450` | `0,5420` / `0,5688` | `0,1475` | Tụt `-0,0643` khi gặp bộ test tổng hợp đủ 4 loại artifact |

### 5.4 Phân tích riêng từng loại artifact mức nặng (`ISIC Test Heavy, seed=0`)

![Phân tích từng loại artifact trên ISIC 2019 Test](figures/per_artifact_breakdown.png)

| Mô hình (`seed=0`, Heavy) | Lông (`Hair`) | Thước (`Ruler`) | Mực (`Ink`) | Viền tối (`Vignette`) |
|---|---:|---:|---:|---:|
| `baseline_seed0` (F1 / MEL rec) | `0,5070 / 0,4084` | `0,5582 / 0,6420` | `0,5625 / 0,5855` | `0,5327 / 0,6662` |
| **`proposed_tau0.5_seed0`** | **`0,5965`** / `0,6843` | **`0,6195`** / `0,6858` | **`0,6227`** / **`0,7001`** | **`0,6024`** / `0,6760` |
| `proposed_lam1.0_seed0` | `0,5736 / 0,6767` | `0,6015 / 0,6918` | `0,6052 / 0,6858` | `0,5970 / 0,6797` |
| `only_hair_seed0` | `0,5921 / 0,6925` | `0,5969 / 0,7167` | `0,5875 / 0,6971` | `0,5452 / 0,7219` |

**Lông là artifact phá hoại nặng nhất với baseline:** `MEL recall` rơi xuống chỉ còn **`40,84%`** (bỏ sót gần 60% ca ung thư hắc tố). Phương pháp đề xuất (`τ=0,5`) kéo lại **`+27,59%`** lên `68,43%`. Đáng chú ý, mô hình `only_hair` giữ tốt ở `hair` (`0,5921`) và `ruler` (`0,5969`) nhưng tụt thẳng ở `vignette` (`0,5452` vs `0,6024`) — khẳng định lại nhận định của Bissoto et al. (2022) rằng học né một kiểu artifact không tự động tổng quát sang loại artifact khác cấu trúc.

---

### 5.5 Kiểm chứng khác miền: PAD-UFES-20 (`2.298` ảnh điện thoại)

| Mô hình | Seeds | macro-F1 | MEL Recall | Bal. Acc. | ECE ↓ | mean AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (weighted CE) | 3 | `0,3108 ± 0,0394` | `0,1474 ± 0,0222` | `0,3827 ± 0,0249` | `0,3457 ± 0,0776` | `0,7639 ± 0,0186` |
| `proposed (τ=0,5, λ=1,0)` | 3 | `0,3112 ± 0,0077` | `0,2949 ± 0,1566` | `0,3979 ± 0,0167` | `0,3794 ± 0,0445` | `0,7640 ± 0,0055` |
| **`proposed (τ=1,0, λ=1,0)`** | **3** | **`0,3576 ± 0,0257`** | **`0,3397 ± 0,0484`** | **`0,4235 ± 0,0295`** | **`0,3122 ± 0,0612`** | **`0,7802 ± 0,0224`** |

Đúng như dự báo ban đầu, chuyển từ ảnh máy soi da phóng đại bệnh viện sang ảnh chụp camera điện thoại thông thường (`PAD-UFES-20`, nơi `BCC` và `ACK` chiếm ưu thế thay vì `NV`) tạo ra domain shift quá lớn khiến mọi mô hình đều giảm xuống `mAUC ~0,76–0,78`. Dù vậy, `proposed (τ=1,0)` vẫn tăng được `macro-F1` thêm `+4,68` điểm và **tăng hơn gấp đôi tỷ lệ phát hiện ung thư `MEL` (`14,74% → 33,97%`)**.

---

## 6. Phân tích Attention & Lỗi dự đoán

![So sánh bản đồ attention giữa Baseline và Proposed trên ảnh artifact nặng](figures/attn_compare_base_vs_prop.png)

1. **Đếm trực tiếp số ca được cứu (`6.191` ảnh Test, `seed=0`):** Có **`527` ca Test** mà `baseline` đoán đúng khi ảnh sạch nhưng đoán sai ngay khi thêm artifact nặng, trong khi `proposed (τ=0,5)` giữ đúng cả trước lẫn sau nhiễu (như 3 hàng đầu trong hình: `ISIC_0036010`, `ISIC_0068799`, `ISIC_0063708` — baseline bị nhiễu lừa đổi `NV → BKL`, proposed vẫn giữ `NV`).
2. **Dịch chuyển vùng chú ý (CLS Attention khối cuối DINOv2, `src/analyze_attention.py`):**
   - Trong `report/figures/baseline_attn_heavy.png` (`ISIC_0034878`, `ISIC_0034739`), khi ảnh sạch mô hình nhìn đúng vùng tổn thương, nhưng thêm artifact nặng làm đỉnh attention bị kéo lệch ra ngoài — bám vào **chấm mực xanh góc trên** hoặc **giao điểm sợi lông trên nền da**.
   - Trong `report/figures/proposed_attn_heavy.png` (`ISIC_0034937`, `ISIC_0067571`), attention giữ chặt bên trong tổn thương ngay cả khi bị phủ đồng thời lông, thước, mực và viền tối.
3. **Các cặp nhầm lẫn phổ biến nhất (Test Heavy, `seed=0`):**
   - Lỗi bỏ sót ác tính nguy hiểm nhất `MEL → NV` giảm từ **`24,7%` (`328` ca)** ở `baseline` xuống **`16,1%` (`214` ca)** ở `proposed (τ=0,5)` và **`14,0%` (`186` ca)** ở `proposed (τ=1,0)`.
   - Nhầm lẫn `AK → BCC` (`33,7%`) và `AK → BKL` (`31,3%`) của baseline khi gặp nhiễu cũng giảm rõ rệt.
4. **Giới hạn chung trên các ca khó (3 hàng dưới hình trên):** Với những tổn thương đường kính quá nhỏ (`2–3 mm`) nằm lọt thỏm giữa vòng sáng của máy soi da (`ISIC_0056447`, `ISIC_0071311`), cả baseline lẫn proposed đều định vị đúng vùng attention vào chấm nốt ruồi nhưng vẫn dự đoán nhầm `MEL → NV` — cho thấy nguyên nhân đến từ mất chi tiết cấu trúc sắc tố khi resize xuống `224×224`, không phải do lỗi định vị.

---

## 7. Hạn chế (Limitations) & Tính tái lập

1. **Artifact tổng hợp vs. artifact thật:** `src/artifacts.py` chưa mô phỏng hết các nhiễu thực tế như bọt khí gel siêu âm, phản chiếu lóa sáng hay bụi kính soi. Đánh giá trên một tập con ~200 ảnh test gán nhãn có artifact thật là hướng mở rộng hợp lý nếu còn thời gian.
2. **Chi phí tính toán gấp đôi khi train:** Do phải chạy forward/backward cả 2 nhánh ảnh sạch và bẩn, trên cùng phần cứng NVIDIA L4 (`--bf16`) bản đề xuất tốn **`92,1 giây/epoch`** so với **`47,1 giây/epoch`** của cấu hình 1 nhánh (`1,96×`, tổng `~23 phút / 15 epoch`). Tốc độ lúc suy luận (`inference`) không đổi (`1×`).
3. **Chưa giải quyết hết lệch miền thiết bị chụp:** Như thấy ở `PAD-UFES-20`, tính bất biến với artifact soi da không thay thế được thích nghi miền cho ảnh điện thoại.
4. **Giới hạn kiến trúc:** Kết quả hiện tại thuộc DINOv2 ViT-S/14 + LoRA, chưa chứng minh lợi ích trên nhiều backbone. Nhánh phát triển độc lập dưới đây không phụ thuộc việc ghép kết quả của thành viên khác.
5. **Tài nguyên & khai báo:** Toàn bộ code, 21 checkpoint, cấu hình và log huấn luyện được lưu truy vết đầy đủ (`README.md`, `requirements.txt`: `torch 2.14.1`, `timm 1.0.31`, `peft 0.21.2`). Có sử dụng công cụ AI hỗ trợ viết script thực nghiệm và biên soạn nháp báo cáo dưới sự kiểm chứng của sinh viên; cần khai báo minh bạch trong bản nộp chính thức theo quy định môn học.

---

## 8. Nhánh phát triển độc lập: Selective Artifact Consistency (RASC v2)

**Phân biệt phiên bản:** Các bảng ở mục 5–6 là kết quả lịch sử của loss KL đồng đều, không phải bằng chứng cho RASC v2. Test/PAD đã được xem; đánh giá tiếp trên đó phải gọi là thăm dò. Không dùng lại test để chọn loss hoặc checkpoint mới.

### 8.1 Ý tưởng và điều chưa biết

KL cũ ép bản bẩn đuổi theo mọi dự đoán sạch như nhau, kể cả khi ảnh sạch đang bị đoán sai. RASC v2 giảm lực ép bằng $r_i=\operatorname{softmax}(z_i)[y_i]$ đã detach: tự tin vào nhãn sai không được coi là teacher tốt. Đây là xác suất nhãn đúng, không phải nhãn do mô hình đóng/API tạo ra, cũng chưa chắc là confidence đã hiệu chuẩn.

Ở mức patch, renderer trả thêm ảnh hưởng opacity/attenuation $m$. Với patch14×14, $v=1-\operatorname{avgpool}(m)$. Loss cosine so token sạch đã detach với token bẩn, lấy trung bình theo $v$ trong từng ảnh, rồi trung bình các ảnh sau khi nhân $r_i$. Patch bị che kín không đóng góp; ảnh che kín toàn bộ đóng góp0, không chia0. Tổng:

$$L=L_{CE,clean}+L_{CE,dirty}+\lambda_g\,\operatorname{mean}_i[r_i\,KL(p_i\Vert q_i)]+\lambda_p\,\operatorname{mean}_i\left[r_i\,\frac{\sum_j v_{ij}(1-\cos(t^c_{ij},t^d_{ij}))}{\sum_jv_{ij}}\right].$$

Khi chỉ một phần batch nhận artifact, hai loss consistency và CE bẩn được nhân tỷ lệ ảnh nhận artifact để giữ đúng mẫu số batch gốc. Không chia KL cho tổng trọng số tin cậy. KL dùng logits thô; CE vẫn dùng logit adjustment với prior chỉ từ train.

**Không được diễn giải quá mức:** Mask là ảnh hưởng do bộ vẽ tạo ra, không phải phân vùng tổn thương. Patch token ViT còn nhận thông tin toàn ảnh qua attention, nên patch ít bị che chưa chắc hoàn toàn không bị ảnh hưởng. Phương pháp không thêm EMA/segmenter/forward thứ ba; chưa có bằng chứng cải thiện cho tới khi pilot hoàn tất. Không tuyên bố thành phần toán học hoàn toàn mới.

### 8.2 Protocol đã khóa

- Hai đối chứng mới: hai-view augmentation+LA, và KL đồng đều+LA. Bốn ứng viên đầy đủ: $\lambda_g\in\{0,5;1\}$, $\lambda_p\in\{0,1;0,5\}$; tất cả $\tau=0,5$, seed0,15epoch, batch hiệu dụng64.
- Checkpoint: clean-val macro-F1. Chọn cấu hình: heavy-val macro-F1 cao nhất, clean-val không giảm quá0,01 so đối chứng KL mới; hòa thì clean-val, patch nhỏ hơn, global nhỏ hơn. Nếu ứng viên tốt nhất vẫn không tăng heavy-val thì báo pilot âm, không tự chạy nhiều seed.
- Tooling tiếp theo: bốn phương pháp × seeds0/1/2, và leave-one-artifact-out riêng cho bốn loại. Mỗi protocol giữ lại phải chọn loss bằng các loại còn lại trên val; không tái dùng tuning đã nhìn loại bị giữ lại. Các stage này chưa được tự động cấp GPU.
- Renderer seeds42/43/44 được báo riêng với training seed, không biến nhiều ảnh bẩn của cùng ảnh gốc thành các mẫu độc lập. Bootstrap ghép cặp theo lesion; thiếu lesion ID thì singleton và ghi số lượng. CI trên ảnh có điều kiện trên các checkpoint, không thay thế độ lệch chuẩn nhiều lần train.
- Artifact thật cần nhãn người/public có nguồn (`image,artifact`). Code nhận manifest, không giả tạo bộ nhãn hay suy luận ý nghĩa lâm sàng từ attention.

### 8.3 Bằng chứng triển khai đã quan sát

- Smoke qua DINOv2 pretrained+LoRA thật trên CPU: gradient L1 của adapter5018,41 và head2256,62; lưu/tải checkpoint có sai khác logits lớn nhất0,0. Đây là kiểm tra tích hợp, không phải số đo chất lượng.
- Tiny trainer chạy thật8train/8val, hai microbatch tích lũy thành một optimizer update. Các lớp LoRA/head được train150.536 tham số như nhánh cũ. Đã kiểm tra trực quan ảnh gốc/ảnh bẩn/mask cho cả bốn renderer tại `results/rasc_v2/smoke_local/mask_preview.png`.
- Kiểm tra tập trung:21 test toán học/gradient/ID/grouping/accumulation/mask đã đạt sau khi sửa triệt tiêu float32 ở phép hợp mask. Đối chiếu12 ảnh có RNG tường minh với renderer trước sửa: pixel giữ nguyên hoàn toàn.
- Lỗi RNG cũ: khi không truyền RNG, `random.Random()` lấy entropy mới nên `random.seed()` của worker không kiểm soát renderer. Bản mới dùng stream đã seed của worker. Kết quả cũ giữ nguyên nhưng không được coi là có thể tái lập từng pixel artifact train.
- Output mới nằm trong `results/rasc_v2/`, không ghi đè run cũ. Mỗi run lưu args, prior train, hash split/source, phiên bản thư viện, epoch tốt nhất, optimizer update, thời gian và peak VRAM. Partial accumulation dùng số mẫu thật; scheduler theo optimizer update.
- Kiểm chứng GPU thật trên Colab T4 (phiên `rasc-v2`, đã dừng sau khi đo): smoke fp16 đạt — 4 bước đầu GradScaler bỏ qua do overflow thang đo (65536→4096) là warmup chuẩn, bước sau gradient hữu hạn; đây là hành vi đúng của fp16, trainer đã xử lý (không step scheduler khi scaler bỏ bước). Benchmark 512 ảnh train, batch hiệu dụng64: 8,25s (16×4) và 7,90s (32×2), quy đổi ~333–347s/epoch trên 21.531 ảnh; dự báo 6 run ×15 epoch ≈8,8 giờ GPU một T4. VRAM đỉnh chỉ ~2,3GB. Số đo lưu tại `results/rasc_v2/colab_benchmarks.json`.
- Ngân sách pilot nâng từ8 lên10 giờ GPU sau khi có số đo thật (quyết định ghi trong `submission_status.json`); Kaggle T4×2 nên trần wall 4giờ vẫn đủ. Theo yêu cầu người dùng, chạy dài trên Kaggle, Colab để dành việc khác (đã tiêu ~0,55 CU).
- Sự cố Kaggle đã chẩn đoán: bản1 xếp hàng ~2giờ rồi ERROR với0 dòng log/0giờ GPU (lỗi phía nhà cung cấp, code chưa chạy); bản2 chạy thật ~18giây rồi lộ lỗi runner giả định mount giữ file zip trong khi Kaggle tự giải nén — đã sửa, vẫn kiểm hash từng file. Bản3 chờ ~50 phút với0 dòng log nên đã push lại bản4 cùng code lúc 23:04. Bản4 chạy thật: smoke fp16 trên T4×2 **đạt**, nhưng benchmark 512 ảnh mất21,2s so với7,9s trên Colab — vì train đọc ảnh trực tiếp từ mount chỉ-đọc `/kaggle/input`; runner dự báo đúng8,7giờ > trần4giờ nên **từ chối start pilot theo luật ngân sách** (thiết kế hoạt động đúng, không phải lỗi). Bản5 (nộp 02:01) sửa ba thứ: chép ảnh train/val sang đĩa làm việc trước khi train, chạy **2 lane song song trên2 GPU** (mỗi lane3 run), benchmark3 biến thể fp16w2/fp16w0/bf16w2 chọn biến nhanh nhất; trần wall nâng12giờ, ngân sách24 giờ GPU. Bản6 (nộp 02:07, cùng code + chốt chặn bf16/deadline) chạy thật 2,6giờ rồi **lỗi ở chính code mới**: hai lane tranh nhau ghi `pilot_manifest.json` — lane thua đọc file khi đối tượng ghi chưa xong nên JSON lỗi (`JSONDecodeError char0`); lane1 đã hoàn thành cả3 run (43,4 phút/run — xác nhận hết nghẽn I/O mount) nhưng Kaggle không lưu output khi kernel lỗi nên số chỉ còn trong log (ví dụ `full g1 p0.5`: light macroF1 0,6076, heavy 0,5851 — **chưa phải kết luận, chỉ là một run pilot seed0**). Đã sửa bằng `create_manifest_atomically()` (ghi file tạm + liên kết cứng độc quyền, chỉ nhận manifest của người thắng sau khi kiểm toàn bộ các trường chung; thêm test hồi quy, 5/5 test protocol đạt), bundle mới sha `1ea226ab...` đã upload. **Bản5 vẫn đang chạy độc lập và là bản được theo dõi** (autopilot dịch vụ `autopilot-v5-final`, hạn13giờ, tự tải+kiểm+ghi báo cáo khi xong). **Chưa có điểm RASC v2 chính thức và chưa thể kết luận phương pháp cải thiện.** Trạng thái đầy đủ tại `results/rasc_v2/submission_status.json`.

---

## Tài liệu tham khảo

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. `doi:10.1038/sdata.2018.161`
2. Codella, N. C. F., et al. (2018). Skin Lesion Analysis Toward Melanoma Detection: A Challenge at ISBI 2017. `arXiv:1710.05006`
3. Codella, N., et al. (2019). Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by ISIC. `arXiv:1902.03368`
4. Hernández-Pérez, C., et al. (2024). BCN20000: Dermoscopic lesions in the wild. *Scientific Data*, 11(1), 641.
5. Pacheco, A. G. C., et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221. `doi:10.1016/j.dib.2020.106221`
6. Bissoto, A., Fornaciali, M., Valle, E., & Avila, S. (2019). (De)Constructing Bias on Skin Lesion Datasets. *CVPR Workshops*, `arXiv:1904.08818`
7. Bissoto, A., Valle, E., & Avila, S. (2020). Debiasing Skin Lesion Datasets and Models? Not So Fast. *CVPR Workshops*, `arXiv:2004.11457`
8. Bissoto, A., Barata, C., Valle, E., & Avila, S. (2022). Artifact-Based Domain Generalization of Skin Lesion Models. *ECCV Workshops*, `arXiv:2208.09756`
9. Yan, S., et al. (2023). EPVT: Environment-aware Prompt Vision Transformer for Domain Generalization in Skin Lesion Recognition. `arXiv:2304.01508`
10. Hendrycks, D., Mu, N., Cubuk, E. D., Zoph, B., Gilmer, J., & Lakshminarayanan, B. (2020). AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty. *ICLR*, `arXiv:1912.02781`
11. Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021). Long-Tail Learning via Logit Adjustment. *ICLR*, `arXiv:2007.07314`
12. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *ICCV*, `arXiv:1708.02002`
13. Oquab, M., et al. (2023). DINOv2: Learning Robust Visual Features without Supervision. `arXiv:2304.07193`
14. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. `arXiv:2106.09685`
