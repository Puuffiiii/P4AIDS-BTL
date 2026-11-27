# RESEARCH BLUEPRINT — DATA-CENTRIC JAPANESE NLP

**Tên đề tài chính thức (English):** **Investigating Spurious Textual Features and Their Impact on Japanese News Category Classification**  
**Tên đề tài (Vietnamese):** **Nghiên cứu ảnh hưởng của các đặc trưng văn bản gây sai lệch đến việc phân loại chuyên mục tin tức tiếng Nhật**  
**Môn học:** CO3135 — Programming for Artificial Intelligence and Data Science (P4AI-DS)  
**Hình thức:** Bài tập lớn nghiên cứu thực nghiệm, triển khai bằng Python/Jupyter Notebook  
**Phiên bản tài liệu:** 1.0 · 27/11/2026  
**Trạng thái:** Đã chốt hướng nghiên cứu và phương pháp; **chưa kiểm chứng schema của bản sao Kaggle bằng cách mở file; chưa huấn luyện mô hình; chưa có kết quả thực nghiệm.**

> **QUAN TRỌNG:** Đây là tài liệu nền (*research specification + report-writing source*) để nhóm lập trình, ghi nhận kết quả và sau đó đưa cho AI soạn báo cáo. Không được biến các giả thuyết, bảng trống hoặc số liệu minh họa thành phát hiện thực nghiệm. Mọi ký hiệu `[TO_VERIFY]`, `[TO_FILL]`, `[RESULT_PENDING]` phải được xử lý trước khi nộp.

---

## 0. HƯỚNG DẪN SỬ DỤNG TÀI LIỆU VÀ NHỮNG QUYẾT ĐỊNH ĐÃ CHỐT

### 0.1. Một câu giải thích đề tài

Nhóm nghiên cứu **mô hình phân loại chuyên mục tin tức tiếng Nhật có thực sự dựa vào nội dung hữu ích, hay phụ thuộc quá mức vào các dấu hiệu văn bản không thiết yếu (ví dụ mẫu chữ ký ban biên tập, tên kênh, footer lặp lại)**; sử dụng thí nghiệm loại bỏ/che dấu tín hiệu để kiểm tra tác động đến chất lượng và tính ổn định của phân loại.

Phân loại văn bản là **phương tiện kiểm chứng**; **đối tượng nghiên cứu** là tính đáng tin cậy của dữ liệu, lựa chọn đặc trưng và độ bền vững của kết quả khi biểu diễn văn bản thay đổi.

### 0.2. Những quyết định lõi

| Hạng mục | Quyết định | Lý do |
|---|---|---|
| Domain | Natural Language Processing (NLP), Japanese text | Dữ liệu tự nhiên tiếng Nhật, có đặc thù phân đoạn từ |
| Subfield | Supervised multi-class document classification; dataset quality; shortcut learning; robustness | Liên kết câu hỏi khoa học với công cụ ML |
| Dữ liệu đích | **Livedoor News Corpus**; ưu tiên bản Kaggle do người dùng chỉ định | Nguồn dữ liệu công khai, có nhãn chuyên mục |
| Target | `category`: **published news category / source channel** | Không đánh tráo với nhãn chủ đề ngữ nghĩa thuần túy |
| Input chính | `title`, `content`/`body`; các tổ hợp của chúng | Có thể làm ablation rõ ràng |
| Metadata | URL, ngày, ID, tên file | Chỉ để truy vết, EDA, chia tập, phát hiện leakage |
| Baseline | Majority-class predictor và char-level TF-IDF + Linear SVM | Đơn giản, mạnh, giải thích được |
| Intervention | Chỉ che dấu marker biên tập được xác minh là **không thiết yếu với nội dung** | Tránh làm hỏng nhãn bằng xóa từ thực sự liên quan |
| Primary predictive metric | **Macro-F1 trên held-out test gốc** | Không để lớp đông lấn át lớp ít |
| Primary robustness diagnostic | **Paired Robustness Gap (ΔMacro-F1)** | Đo tác động có điều kiện của phép biến đổi |
| Secondary behavioral diagnostics | Eligible Flip Rate, Correct-to-Wrong Rate, Wrong-to-Correct Rate, Worst-Class Recall, difference-in-gaps | Giải thích tại sao, nơi nào, ai bị tác động |
| Probability/selective metrics | Multiclass Brier, ECE, risk–coverage/AURC **chỉ nếu** có xác suất/điểm tin cậy được xử lý hợp lệ | Không lạm dụng metric không phù hợp |
| Kết quả cuối | >= 3 insights có bằng chứng, không phải 3 dự đoán | Đúng yêu cầu giảng viên |

### 0.3. Thứ tự bằng chứng

- **[S — Source verified]:** Chi tiết đã đối chiếu với nguồn nhà phát hành hoặc tài liệu học thuật; có URL trong *References*.
- **[D — Dataset pending]:** Sẽ kiểm tra trên file dữ liệu Kaggle thực tải về; chưa được khẳng định.
- **[H — Hypothesis]:** Giả thuyết có khả năng đúng hoặc sai; không được viết là kết quả.
- **[E — Experiment pending]:** Đánh giá phải được chạy trên dữ liệu thực; không được bịa số.
- **[P — Proposal]:** Quy trình/method do nhóm đề xuất; cần nhất quán với nguồn và logic nghiên cứu.

### 0.4. Phạm vi học thuật, bảo đảm không đổi bài toán

1. Không tuyên bố mô hình 'hiểu tiếng Nhật' chỉ vì accuracy cao. Kết quả là trên nhiệm vụ **dự đoán chuyên mục nguồn phát hành**.
2. Không gọi một feature là **spurious** chỉ do hệ số lớn hoặc xuất hiện thường xuyên; phải có căn cứ không liên quan ngữ nghĩa/chức năng và thí nghiệm đối chứng.
3. Không coi một câu trả lời do AI dự đoán là nhãn đúng; ground truth là nhãn xuất bản có thể chưa hoàn hảo.
4. Không kết luận độ bền vững trên 'tin tức Nhật hiện đại' chỉ từ dữ liệu gốc thu thập năm 2012.
5. Không tái phân phối nguyên văn các bài báo hoặc kho văn bản đã sửa nếu điều khoản **CC BY-ND** không cho phép. Chỉ chia sẻ mã, số liệu tổng hợp, các số nhận dạng không nhạy cảm và tài liệu theo điều kiện giấy phép.

---

# CHƯƠNG 1. INTRODUCTION — GIỚI THIỆU VẤN ĐỀ NGHIÊN CỨU

## 1.1. Bối cảnh (Research background)

Phân loại văn bản (*text classification*) là một nhiệm vụ cốt lõi của NLP, được sử dụng để tổ chức bài báo, lọc nội dung và hỗ trợ truy xuất thông tin. Cách tiếp cận giám sát (*supervised learning*) xây dựng hàm ánh xạ từ một tài liệu văn bản sang một nhãn đã quan sát, ví dụ chuyên mục xuất bản của bài báo. Khi dữ liệu là tiếng Nhật, biểu diễn văn bản trở thành một quyết định quan trọng vì hệ thống chữ viết kết hợp Kanji, Hiragana, Katakana, ký tự Latin và chữ số; ranh giới từ không được thể hiện một cách ổn định bằng dấu cách như nhiều văn bản tiếng Anh. Cách dùng character n-gram và tách từ hình thái bằng công cụ như Sudachi cần được so sánh trong ngữ cảnh bài toán cụ thể [2].

Các benchmark truyền thống thường đánh giá mô hình bằng accuracy hoặc F1 trên tập dữ liệu giữ lại (*held-out set*). Tuy nhiên, nếu có những cụm văn bản đặc trưng riêng của từng chuyên mục, mô hình có thể phân loại đúng do nhận diện cách trình bày, chữ ký biên tập hoặc nguồn phát hành thay vì chỉ dựa vào thông tin nội dung. Đây là một dạng **shortcut learning** hoặc phụ thuộc vào *spurious correlations*. Khái niệm shortcut learning đã được nghiên cứu trong khoa học máy học [3]; phương pháp kiểm thử hành vi vượt ra ngoài accuracy cũng đã được hệ thống hóa trong CheckList [4].

Livedoor News Corpus phù hợp để đặt câu hỏi vì nhãn của nó gắn với **các kênh/chuyên mục xuất bản**. Sự thật này vừa giúp thiết kế nhiệm vụ supervised learning rõ ràng, vừa đặt ra rủi ro phân loại có thể đoán được nhờ tín hiệu biên tập. Dù vậy, **sự tồn tại cụ thể của các marker lặp lại, mức ảnh hưởng và hướng tác động trong bản Kaggle đều chưa được kiểm chứng**. Chúng chính là đối tượng phải khảo sát thực nghiệm.

## 1.2. Định nghĩa vấn đề (Problem statement)

Câu hỏi trung tâm:

> **To what extent do Japanese news category classifiers rely on potentially spurious, source-specific textual features rather than content-related information, and can targeted preprocessing improve robustness without unacceptable loss of classification performance?**

Diễn giải: Mức độ mô hình phụ thuộc vào dấu hiệu biên tập không thiết yếu là bao nhiêu? Nếu che dấu chúng, nhãn dự đoán có thay đổi không? Có thể cải thiện độ ổn định bằng một pipeline đơn giản, minh bạch hay không? Hiệu năng trên văn bản gốc phải đánh đổi bao nhiêu?

Vấn đề **không phải** 'đạt 99% accuracy'. Vấn đề là **khả năng diễn giải và độ tin cậy của một kết quả trông có vẻ tốt**.

### Điều không nằm trong phạm vi

- Không xác định tin thật/tin giả; không đánh giá độ chính xác nội dung báo chí.
- Không dịch máy Nhật–Anh, không tạo văn bản, không dự đoán giá chứng khoán.
- Không xây bộ phân loại các chủ đề ngữ nghĩa độc lập mới nếu chưa có người gán nhãn.
- Không chứng minh chuyển giao cho báo chí đương đại nếu không có *external test set*.

## 1.3. Mục tiêu (Research objectives)

**Mục tiêu chung:** Đo lường và giải thích ảnh hưởng của lựa chọn trường văn bản, đặc trưng ngôn ngữ và tín hiệu biên tập đối với hiệu năng và độ bền vững của phân loại chuyên mục tin tức tiếng Nhật.

**O1 — Hiểu dữ liệu:** Lập data dictionary, kiểm tra schema, class distribution, dữ liệu thiếu, trùng lặp, phần văn bản thực sự thuộc bài và các artifact.  
**O2 — Giải thích feature:** Xác định những đặc trưng nào được mô hình sử dụng và loại nào có nguy cơ là shortcut; kiểm tra bằng ví dụ thực tế.  
**O3 — Định lượng giá trị input:** So sánh riêng `title`, `body` và kết hợp, giữ nguyên model/split/metric.  
**O4 — Thử nghiệm có đối chứng:** Thiết kế phép che dấu marker, bổ sung đối chứng che dấu ngẫu nhiên tương xứng nếu khả thi, đo sự thay đổi hành vi.  
**O5 — Đề xuất cải thiện:** Xây dựng preprocessing hạn chế reliance mà vẫn bảo toàn nội dung; phân tích trade-off.  
**O6 — Rút insight:** Kết luận từ dữ liệu, số liệu và phân tích lỗi; công bố kết quả âm tính nếu giả thuyết không được xác nhận.

## 1.4. Research Questions và operationalization

| ID | Research question (English) | Cần biết cụ thể | Evidence / thí nghiệm trả lời |
|---|---|---|---|
| **RQ1** | Which textual and editorial features are associated with published category labels, and which of them are potentially spurious? | Feature nào xuất hiện phổ biến, feature nào bị ảnh hưởng bởi nguồn, feature nào có ý nghĩa chủ đề? | EDA, top n-gram coefficients, class-conditional frequency, kiểm tra thủ công + audit marker |
| **RQ2** | How do the choices of text fields and Japanese text representation affect classification quality? | Title, body, concat, char n-gram, word tokenization khác nhau ra sao? | Input ablation E2, tokenizer ablation E3; Macro-F1, per-class F1, chi phí |
| **RQ3** | How sensitive are predictions to the removal of non-semantic editorial markers? | Bao nhiêu dự đoán đổi, đổi từ đúng→sai hay sai→đúng, lớp nào ảnh hưởng nhiều? | E4 paired perturbation, ΔMacro-F1, eligible flip / C→W / W→C, case study |
| **RQ4** | Can a targeted data-centric mitigation improve robustness with an acceptable clean-data performance trade-off? | Pipeline trước/sau xử lý có làm giảm phụ thuộc shortcut? | E5 2×2 train original/masked × test original/masked, difference-in-gaps, CI, cost |

**Một câu hỏi chính, bốn góc kiểm chứng**: RQ1 mô tả lý do cần điều tra, RQ2 kiểm tra cách dùng cột, RQ3 đo tác động, RQ4 kiểm tra phương án xử lý.

## 1.5. Giả thuyết (Hypotheses, không phải kết luận)

- **H1 [H]:** Một số mẫu văn bản có chức năng biên tập (nếu tồn tại và có thể nhận diện) tương quan với chuyên mục, và khi loại bỏ chúng mô hình có thể mất một phần hiệu năng.
- **H2 [H]:** Sự đóng góp của title/body và cách tokenization phụ thuộc vào từng chuyên mục; kết hợp hai trường có thể không luôn vượt mỗi trường riêng.
- **H3 [H]:** Mô hình được huấn luyện trên văn bản chưa xử lý có tỷ lệ đổi dự đoán cao hơn khi bị che dấu marker so với mô hình được huấn luyện với can thiệp có mục tiêu.
- **H4 [H]:** Độ bền vững và hiệu năng gốc có thể tạo ra trade-off; không có mô hình duy nhất thắng trên mọi mục tiêu.

**Falsification:** Nếu không có marker thích hợp, H1/H3 không kiểm chứng được bằng phép thử đề xuất; phải công khai và chuyển sang phân tích dữ liệu đã xác minh. Nếu marker bị xóa nhưng kết quả không thay đổi đáng kể, H1/H3 không được hỗ trợ. Không 'chọn' kết quả bằng cách thử vô hạn phép biến đổi trên test.

## 1.6. Đóng góp kỳ vọng và đối tượng sử dụng

**Đóng góp kỳ vọng, không khẳng định mới so với toàn ngành:** (i) bảng kiểm toán dữ liệu Livedoor theo phiên bản xác định; (ii) một baseline minh bạch có kiểm tra leakage; (iii) bộ thí nghiệm can thiệp ngôn ngữ có kiểm soát; (iv) các metric tách biệt **đúng sai** khỏi **ổn định**; (v) tối thiểu ba insight thực nghiệm và giới hạn áp dụng. Người dùng kết quả là người phát triển hệ thống lọc tin, nhóm NLP cần đánh giá nguồn dữ liệu và giảng viên quan tâm lý giải lựa chọn mô hình.

## 1.7. Phạm vi và giới hạn sơ bộ

- Dữ liệu chỉ gồm các bài được nhà phát hành đưa vào corpus, tải khoảng tháng 9/2012 [1]; không đại diện ngẫu nhiên cho mọi tin tức tiếng Nhật.
- Nhãn quan sát là kênh/chuyên mục đã xuất bản, nên có thể giao nhau về chủ đề ngữ nghĩa.
- Khả năng phân tích `title`, `content`, `date`, `url` trên bản Kaggle là **[D]**, dù định dạng nguồn gốc và một loader công khai đã xác minh được.
- Thuật toán chủ đạo là ML cổ điển để giữ khả năng truy nguyên; Deep Learning chỉ là đối chứng mở rộng.

## 1.8. Sản phẩm kết thúc chương 1

Báo cáo phải có **problem statement**, bản đồ RQ–thí nghiệm–metric, phạm vi có thể kết luận, tiêu chí thành công tối thiểu. **Không** chèn bất kỳ giá trị F1 hoặc tuyên bố tìm được shortcut vào Introduction khi chưa chạy.

---

# CHƯƠNG 2. LITERATURE REVIEW & THEORETICAL FRAMEWORK

## 2.1. Nhiệm vụ phân loại văn bản tiếng Nhật

**Document classification:** Với tài liệu văn bản \(x\), dự đoán nhãn \(y\in\{1,\ldots,K\}\). Trong dự án, \(K\) phải lấy từ dataset thực tế; corpus gốc có 9 kênh, còn bản Kaggle có thể đã chọn tập con. *Task definition* phải cố định trước huấn luyện.

Với các bài báo cùng nguồn, các từ khóa, phong cách trình bày và tên kênh có thể đều đóng vai trò tín hiệu. Về mặt thống kê, mô hình không tự phân biệt được đâu là biểu hiện ngữ nghĩa hợp lệ và đâu là artifact ngẫu nhiên nếu chỉ được tối ưu trên nhãn nguồn phát hành. Vì vậy, đánh giá có đối chứng là cần thiết.

## 2.2. Text representation

### 2.2.1. Character-level TF-IDF

Không yêu cầu bộ tách từ. Mỗi văn bản được chuyển thành vector trọng số TF-IDF của các chuỗi ký tự có độ dài \(n\). Ví dụ từ `スマートフォン`, các 2-gram gồm `スマ`, `マー`, `ート`... Phù hợp để làm baseline chống phụ thuộc vào một tokenizer cụ thể; nhưng có thể có các n-gram không mang nghĩa rõ và học ký tự biên tập nếu chúng tương quan với nhãn.

### 2.2.2. Word-level tokenization bằng Sudachi

Sudachi cung cấp các *split modes* A, B, C tương ứng mức chia chi tiết khác nhau [2]; ví dụ các danh từ ghép có thể bị tách nhỏ hoặc giữ lại. Câu hỏi thực nghiệm là liệu việc giữ từ ghép dài hay từ đơn vị ngắn hơn giúp phân biệt chuyên mục và/hoặc thay đổi độ nhạy marker. **Không mặc định từ được chia nhỏ hơn luôn tốt hơn**.

### 2.2.3. Frozen contextual embeddings — tùy chọn

Một Transformer tiếng Nhật đã tiền huấn luyện có thể được dùng như **bộ rút trích đặc trưng cố định**; sau đó fit Logistic Regression trên embeddings được cache. Điều này kiểm tra representation ngữ cảnh so với n-gram nhưng không yêu cầu huấn luyện lại toàn bộ Transformer. Nếu dùng mô hình, cần kiểm tra giấy phép, tokenizer tương thích và xử lý độ dài giới hạn. Không bắt buộc để hoàn thành RQ1–RQ4.

## 2.3. Dataset artifacts, label provenance và shortcut learning

**Spurious textual feature (cách dùng trong đề tài):** Đặc trưng có khả năng hỗ trợ dự đoán nhãn trên dataset hiện tại, nhưng không cần thiết để hiểu nội dung cần phân loại và có nguy cơ mất đi khi tài liệu thay đổi định dạng hoặc nguồn xuất bản. Ví dụ *mang tính giả định* là phần footer ghi tên chuyên mục; **không được khẳng định footer như vậy tồn tại trước khi kiểm tra corpus**.

Cần phân biệt:

1. **Legitimate semantic feature:** Từ `スマートフォン` (smartphone) có thể liên quan thật đến tin thiết bị di động; xóa nó thay đổi thông tin nội dung.
2. **Editorial/source marker:** Chuỗi tên kênh hoặc mẫu chữ ký nếu được xác minh là artifact biên tập; che dấu nó có thể giữ nguyên nội dung bài.
3. **Metadata leakage:** URL, thư mục chứa file hoặc mã nhãn có thể trực tiếp nói cho mô hình biết category; nếu đưa vào X là sai thiết kế.
4. **Class overlap:** `smax` và `it-life-hack` có thể chứa nội dung giao nhau; đây không tự động là gán nhãn sai, vì nhãn ở đây là kênh.
5. **Random correlation:** Các n-gram ngẫu nhiên dự đoán tốt trong một split nhỏ; cần kiểm tra qua fold/seed và hold-out.

Shortcut learning được thảo luận như một rủi ro xuyên suốt mô hình ML [3], còn CheckList đề xuất kiểm thử **invariance** trước các thay đổi không làm đổi nhãn [4]. Hai cơ sở này hỗ trợ ý tưởng stress test, nhưng không tự chứng minh hiện tượng trên Livedoor.

## 2.4. Related Work có nguồn kiểm chứng

| Nguồn | Vấn đề và phương pháp đã thực hiện | Tính liên quan | Giới hạn khi chuyển sang đề tài |
|---|---|---|---|
| RONDHUIT, Livedoor News Corpus [1] | Nhà phát hành corpus: 9 kênh, thu thập 2012, đã cố gắng loại thẻ HTML, license theo bài | Nguồn gốc và phạm vi nhãn | Không xác nhận schema bản Kaggle hiện hành |
| Takaoka et al. 2018, Sudachi [2] | Tokenizer tiếng Nhật, chia nhiều mức và chuẩn hóa biểu diễn | Căn cứ chọn A/B/C, phân tích feature | Không phải báo cáo hiệu năng riêng cho Livedoor |
| Geirhos et al. 2020 [3] | Phân tích shortcut learning trong mạng học sâu | Cơ sở khái niệm shortcut | Không được suy ra shortcut chắc chắn tồn tại trên corpus này |
| Ribeiro et al. 2020, CheckList [4] | Kiểm thử hành vi NLP vượt ra ngoài điểm dự đoán | Invariance/behavioral stress testing | Phép biến đổi phải phù hợp ngữ nghĩa và được kiểm tra |
| Kikuta & Shinnou 2021 [5] | Dùng mix-up với BERT cho phân loại Livedoor, đánh giá ảnh hưởng cách chọn tài liệu để trộn | Related work trực tiếp trên cùng corpus | Tập trung nâng accuracy từ augmentation, không phải trọng tâm data-centric shortcut của nhóm |
| Dror et al. 2018 [6] | Hướng dẫn kiểm định ý nghĩa thống kê trong NLP | Cơ sở thiết kế bất định/paired tests | Không tự thay thế yêu cầu có dữ liệu và thiết kế đúng |
| scikit-learn metric documentation [7] | Định nghĩa macro-F1, balanced accuracy, Brier score | Chuẩn hóa metric | Không cung cấp metric thiết kế riêng cho can thiệp marker |
| Geifman & El-Yaniv 2017 [8] | Selective classification: trade-off risk–coverage | Phần mở rộng nếu cần hệ thống từ chối dự đoán | Không bắt buộc nếu thiếu confidence đáng tin cậy |

**Lưu ý literature review:** Không tuyên bố 'chưa từng có ai' nghiên cứu robustness của Livedoor. Chỉ nói **các nguồn đã khảo sát chưa trả lời trực tiếp** RQ1–RQ4 theo cùng quy trình và phiên bản dữ liệu mà nhóm chọn; bổ sung khảo sát tài liệu khi viết báo cáo chính thức.

## 2.5. Research gap xác định có điều kiện

Nhóm tập trung vào khoảng giao nhau giữa (a) phân loại các chuyên mục tin tức tiếng Nhật, (b) tính hợp lệ của các tín hiệu văn bản dùng để dự đoán nhãn, và (c) đánh giá **prediction invariance** khi loại bỏ marker đã kiểm chứng. Điểm khác biệt chính nằm ở **câu hỏi dữ liệu và thiết kế đánh giá**, không nằm ở phát minh thuật toán mới.

## 2.6. Khung nghiên cứu khái niệm

```text
Dataset provenance & label definition
                 |
                 v
Japanese title/body + source/editorial artifacts
                 |
           (EDA + audit)
                 v
     Feature representation decision
          /                     \
   char n-gram             Sudachi tokens
          \                     /
             Fixed classifier
                    |
          Performance on clean text
                    |
     Verified semantics-preserving masking
                    |
          Paired robustness analysis
                    |
          Mitigation + trade-off
                    |
          Evidence-backed insights
```

## 2.7. Sản phẩm kết thúc chương 2

Bảng related work có **ý kiến đã xác minh và liên hệ thực sự**, giải thích khái niệm shortcut, phân biệt semantic features/metadata leakage, lý do dùng character vs Sudachi và cơ sở của robustness testing. Mỗi tuyên bố khoa học phải đi kèm nguồn ngay tại ý liên quan.

---
# CHƯƠNG 3. DATASET UNDERSTANDING, DATA DICTIONARY & EDA

## 3.1. Dataset provenance — đã xác minh và chưa xác minh

**[S] Nguồn phát hành gốc:** Trang RONDHUIT [1] mô tả **livedoor News Corpus**, các bài được thu thập từ 9 kênh tin; dữ liệu được thu thập đầu tháng 9/2012 và đã cố loại phần lớn HTML. Nhà phát hành cung cấp bản plain text `ldcc-20140209.tar.gz` và bản phục vụ Apache Solr. License áp dụng cho mỗi bài là dạng **Creative Commons Attribution–NoDerivatives**; yêu cầu ghi công khác nhau theo category. Nên đọc `LICENSE.txt` trong từng thư mục gốc.

**[S] Quy mô corpus đầy đủ:** Tài liệu/tutorial độc lập về phân loại văn bản tiếng Nhật ghi nhận **7.367 bài ở 9 category** [9]. Loader cộng đồng `shunk031/livedoor-news-corpus` trình bày các trường `url`, `date`, `title`, `content`, `category` với ví dụ các split có tổng 7.367 mẫu [10]. Đây là bằng chứng cho **corpus đầy đủ/biến thể loader tương ứng**, không phải xác nhận bản Kaggle cụ thể.

**[D] Bản Kaggle mục tiêu:** `https://www.kaggle.com/datasets/vochicong/livedoor-news`. Trang Kaggle có địa chỉ xác định, nhưng nội dung file hiện không truy xuất được trực tiếp qua công cụ duyệt web. Một nghiên cứu trước dùng cùng đường dẫn Kaggle báo cáo **một phiên bản 4 lớp với 4.572 văn bản** [11]; điều này cho thấy **không được mặc định bản Kaggle trùng hoàn toàn bản gốc 9 lớp**. Số lớp, số hàng, cột CSV, file thực tế phải đọc từ Kaggle sau khi tải.

### 3.1.1. Nguyên tắc chọn phiên bản

**Phương án A (ưu tiên nếu đáp ứng):** Sử dụng bản Kaggle hiện tại, ghi chính xác ID, phiên bản, tên file, file hash SHA-256, số hàng, cột, tỷ lệ nhãn. Nếu Kaggle có đầy đủ title+body+label thì giữ nguyên phiên bản này xuyên suốt.

**Phương án B (fallback rõ ràng):** Nếu bản Kaggle không có đầy đủ cột, tải bản phát hành gốc RONDHUIT hoặc loader có thể tái tạo từ bản gốc. Phải **công bố nguồn đã đổi và thực hiện toàn bộ EDA/thí nghiệm trên một nguồn thống nhất**. Không trộn ngầm kết quả 4 lớp và 9 lớp.

### 3.1.2. Các category của corpus gốc

| Category slug | Ý nghĩa kênh báo (mô tả khái quát, cần xác nhận từ mẫu bài) | Ghi chú đo lường |
|---|---|---|
| `topic-news` | Tin tức thời sự/tổng hợp | Có thể giao nhau với các kênh khác |
| `sports-watch` | Tin thể thao | Thường có nhân vật và sự kiện thể thao |
| `it-life-hack` | Tin IT, mẹo công nghệ | Có vùng giao với thiết bị và di động |
| `kaden-channel` | Kênh gia dụng/thiết bị điện tử | Có thể xuất hiện các từ công nghệ |
| `movie-enter` | Tin phim ảnh và giải trí | Có thể có nhân vật nổi tiếng, sự kiện |
| `dokujo-tsushin` | Kênh về đời sống/phụ nữ độc thân | Mang tính kênh/chuyên mục chứ không phải ontology chủ đề |
| `smax` | Tin di động, smartphone, gadget | Có thể chồng lấn `it-life-hack` |
| `livedoor-homme` | Kênh hướng đến độc giả nam giới | Tính phong cách biên tập có thể nổi bật |
| `peachy` | Kênh đời sống, phong cách, phụ nữ | Có vùng giao về lifestyle |

**Mối nguy diễn giải:** Một câu về smartphone có thể xuất bản ở `it-life-hack` hoặc `smax`. Nhãn quan sát **không nhất thiết là một chủ đề ngữ nghĩa duy nhất**. Nếu mô hình dự đoán đúng nhãn xuất bản nhờ văn phong đặc trưng, cần thận trọng gọi đó là 'lỗi'; chỉ các marker không mang nội dung và thao tác che dấu giữ nhãn mới là đối tượng stress test chính.

## 3.2. Raw file format của corpus gốc

Theo mã nguồn loader công khai [10], mỗi file `.txt` được tách thành:

```text
Dòng 1: URL nguồn bài báo
Dòng 2: Ngày giờ/timestamp
Dòng 3: Tiêu đề
Dòng 4 trở đi: Nội dung; có phiên bản có dòng trống ngay sau tiêu đề
Thư mục cha: category slug
```

Các loader khác nhau có thể lấy `lines[3:]` hoặc `lines[4:]`, tùy cách xử lý dòng trắng. Vì vậy phải mở 5–10 file gốc để xác nhận format và dùng **một parser thống nhất**. Khi nối các đoạn, bảo lưu phân ranh hợp lý; không loại hết xuống dòng trước khi kiểm tra boilerplate. File parse lỗi phải được log riêng.

## 3.3. Data dictionary / data contract

**Dưới đây là schema chuẩn hóa của nhóm**. Không có nghĩa từng cột đã tồn tại trong Kaggle. Cột 'nguồn' phải xác minh ở audit.

| Field chuẩn hóa | Dtype đích | Source | Chức năng | Dùng làm input ML? |
|---|---|---|---|---|
| `article_id` | `string` | Hash chuẩn hóa URL hoặc đường dẫn, nếu có | ID không đổi, nhóm duplicate, truy vết | **Không** |
| `category` | `category` | Thư mục nguồn hoặc cột label | Target `y` | **Không** (chính là nhãn) |
| `title_raw` | `string` | Dòng/cột tiêu đề | Bảo toàn nguyên trạng | Có, sau kiểm tra |
| `body_raw` | `string` | Dòng/cột nội dung | Bảo toàn nguyên trạng | Có, sau kiểm tra |
| `date_raw` | `string` | Dòng/cột thời gian | Truy vết/đánh giá shift thời gian | Không |
| `publish_datetime` | `datetime64` | Parse `date_raw` | Mô tả thời gian, optional temporal split | Không |
| `url` | `string` | Dòng/cột nguồn | Duplicate/source audit | **Không** |
| `source_file` | `string` | Tên/đường dẫn file | Truy vết, kiểm tra split | **Không** |
| `title_norm` | `string` | Từ `title_raw` | Văn bản đã chuẩn hóa tối thiểu | Có |
| `body_norm` | `string` | Từ `body_raw` | Văn bản đã chuẩn hóa tối thiểu | Có |
| `title_char_count` | `int64` | Tính từ tiêu đề | EDA/ablation phụ | Chỉ nếu đã đăng ký thí nghiệm |
| `body_char_count` | `int64` | Tính từ body | EDA/độ dài | Chỉ nếu đã đăng ký thí nghiệm |
| `kanji_ratio` | `float64` | Unicode script counting | EDA script profile | Chỉ nếu đã đăng ký thí nghiệm |
| `hiragana_ratio` | `float64` | Unicode script counting | EDA | Chỉ nếu đã đăng ký thí nghiệm |
| `katakana_ratio` | `float64` | Unicode script counting | EDA | Chỉ nếu đã đăng ký thí nghiệm |
| `latin_ratio` | `float64` | Unicode script counting | EDA | Chỉ nếu đã đăng ký thí nghiệm |
| `digit_ratio` | `float64` | Unicode script counting | EDA | Chỉ nếu đã đăng ký thí nghiệm |
| `url_count_in_body` | `int64` | Regex detection | Kiểm tra source/footer còn sót | Không trong baseline |
| `marker_present` | `bool` | Quy tắc marker **học từ train** | Cohort đủ điều kiện stress test | **Không** trong mô hình |
| `marker_type` | `category` | Phân loại marker đã duyệt | Phân tích ảnh hưởng | Không |
| `near_duplicate_group` | `string` | Fingerprint/near-dup algorithm | Group-aware split | Không |
| `split` | `category` | Chiến lược chia tập | Theo dõi train/val/test | Không |

**Quy tắc:** Không có cột thời gian thì để `NA`, không tự suy ra ngày từ URL nếu chưa kiểm tra định dạng. Không tự đặt 'nhà xuất bản' nếu dữ liệu chỉ có URL kênh và không xác định được publisher thực tế.

## 3.4. Data validation và câu hỏi phải trả lời

### 3.4.1. Schema & basic audit

- Số file, số hàng, số cột thật; tên file chính xác; extension `.csv`, `.json`, `.txt`, `.tar.gz`.
- `df.shape`, `df.info()`, `df.dtypes`, `df.head()` và mẫu tiếng Nhật hiển thị đúng UTF-8.
- Nhãn `category`: số lượng lớp, giá trị, tần suất, `NaN`, chuỗi lỗi, chuẩn hóa ký tự và khoảng trắng.
- Trường văn bản: tỷ lệ rỗng, trùng chính xác, văn bản rất ngắn và rất dài; không tùy tiện loại bỏ các bài ngắn hợp lệ.
- URL: giá trị trùng, URL đổi nhưng nội dung gần giống; có chứa slug category không?
- Metadata: date parse thành công bao nhiêu phần trăm, dải thời gian, số bài/ngày.
- Raw content: thẻ HTML còn sót, ký tự escape, footer, danh sách bài liên quan, quảng cáo, tên kênh, liên kết.

**Bảng audit yêu cầu:**

| Check | N | % | Quy tắc phát hiện | Quyết định | Có ảnh hưởng train/test? |
|---|---:|---:|---|---|---|
| Missing title | [TO_FILL] | [TO_FILL] | `.isna()` hoặc `str.strip()==''` | [TO_FILL] | [TO_FILL] |
| Missing body | [TO_FILL] | [TO_FILL] | Tương tự | [TO_FILL] | [TO_FILL] |
| Exact duplicate | [TO_FILL] | [TO_FILL] | Hash normalized title+body | [TO_FILL] | [TO_FILL] |
| Near-duplicate | [TO_FILL] | [TO_FILL] | MinHash/Jaccard hoặc cosine char shingles, kiểm tra mẫu | [TO_FILL] | [TO_FILL] |
| HTML/boilerplate | [TO_FILL] | [TO_FILL] | Regex + kiểm tra mẫu | [TO_FILL] | [TO_FILL] |
| Encoding anomalies | [TO_FILL] | [TO_FILL] | Unicode replacement/invalid text | [TO_FILL] | [TO_FILL] |

### 3.4.2. EDA theo từng cột

**`category`:** Bar chart số bài theo lớp; tính prior \(p(y=k)\), minimum support, entropy phân bố; xác định nếu một lớp quá nhỏ để đánh giá Macro-F1 ổn định. **Không** thay nhãn theo cách gộp chủ đề cảm tính.

**`title`:** Độ dài ký tự, tỷ lệ Kanji/Katakana/Hiragana; cụm lặp lại; top document-frequency n-gram theo lớp; ví dụ tiêu đề có nhiều nhóm nội dung. So sánh lexical diversity giữa category, nhưng cảnh báo phụ thuộc độ dài.

**`body`:** Phân bố số ký tự/số dòng; footer/HTML/URL; phần thân có các cụm xuất hiện gần cuối ở nhiều bài; độ dài theo category. Tính tỷ lệ nội dung bị che dấu khi làm perturbation.

**`date`:** Phân bố theo tháng/quý, tần suất xuất bản theo category, thay đổi theo thời gian. **Không khẳng định temporal shift** nếu không có đủ ngày hoặc phạm vi quá hẹp.

**`url`/`source_file`:** Mối liên hệ với category nhằm nhận ra **leakage risk**. Nếu URL chứa category slug, không cho URL vào X. Chỉ dùng để truy vết và nhóm duplicate. Không thực hiện feature importance lên URL như thể đó là một đặc trưng ngôn ngữ hợp lệ.

### 3.4.3. Derived features — lập luận và hạn chế

- **Length:** kiểm tra việc input dài ảnh hưởng đến độ chính xác và chi phí; độ dài không phải lỗi.  
- **Script ratios:** cho phép xem sự khác nhau về cách viết giữa kênh; có thể phản ánh nội dung hợp lệ như từ vay mượn Katakana. Không gọi ratio lớn là noise.  
- **Marker frequency:** kiểm tra có sự hiện diện của chuỗi nhận diện biên tập; từng marker phải có mô tả tại sao là không thiết yếu.  
- **Tokenization statistics:** số token, từ hiếm, OOV relative to training vocabulary, median token length theo A/B/C; mọi vocabulary và IDF chỉ fit trên training.  
- **Near-duplicate cluster size:** một bài được đăng lại có thể làm tăng hiệu năng do tương đồng văn bản; dùng để chia group.

**Tham khảo phương pháp script counting:** sử dụng quy tắc Unicode rõ ràng; ký tự Kanji có thể nằm nhiều block Unicode, các ký hiệu đặc biệt và emoji cần được đếm trong 'other'. Tổng các nhóm phải phù hợp mẫu số, không gộp chữ Hán vào Hiragana hoặc xem chữ Latin là 'lỗi'.

## 3.5. Phân tích tín hiệu nhãn–feature trước mô hình

Tính trên **train/dev**, ví dụ:

- **Document frequency by class**: \(df(t,k)=\sum_i \mathbf{1}[t\in x_i, y_i=k]\).
- **Conditional prevalence**: \(P(t\in x \mid y=k)\), và tỷ lệ tương ứng ở các lớp khác.
- **Smoothed log odds / association**: phục vụ xếp hạng *candidates*, không phải kết luận shortcut.
- **Position in document**: top of page, middle, footer; chuỗi lặp ở cuối nhiều bài đáng kiểm tra về mặt chức năng biên tập.
- **Human review:** người đọc Nhật kiểm tra khoảng 20–30 candidate patterns trên mẫu gồm nhiều category, ghi 'semantic / editorial / uncertain' và lý do; hai người độc lập nếu nhóm đủ người, báo cáo mức đồng thuận và bất đồng.

**Không thể dựa vào correlation để kết luận quan hệ nhân quả.** Marker có tần suất cao là ứng viên kiểm thử, còn tác động được đo bằng thí nghiệm giữ mô hình và đổi đúng một phần văn bản.

## 3.6. Chiến lược phát hiện duplicate và data leakage

1. Tạo ID từ URL hoặc hash normalized text. Lưu cả ID và hash; không dùng đường dẫn sau khi normalize như một predictor.
2. Exact duplicates: cùng title+body sau normalization cơ bản; các bản được lặp lại phải nằm một nhóm.
3. Near duplicates: thử character 5-gram Jaccard hoặc TF-IDF cosine trên mẫu; xác minh vài cặp trước khi chọn ngưỡng; nhóm theo connected components nếu phù hợp.
4. **Chia dữ liệu theo group** để các bài trong cùng group không xuất hiện ở train và test.
5. So sánh tỷ lệ lớp của train/validation/test, không ép mọi class tách cân bằng bằng việc đưa duplicate sang tập khác.
6. Không tính `TfidfVectorizer.fit`, feature selection hoặc danh sách marker nhờ đọc **nhãn test**.

**Lưu ý:** Phát hiện duplicate có thể dùng đặc trưng không giám sát trên toàn kho trước khi chia để định nghĩa group, nhưng mọi bước *học đặc trưng cho mô hình/định nghĩa marker theo nhãn* phải nằm trong training. Tách biệt hai mục đích này trong code.

## 3.7. Dataset fingerprint và thống nhất phiên bản

Tạo file `dataset_manifest.json` chứa:

```json
{
  "dataset_name": "Livedoor News Corpus",
  "download_page": "https://www.kaggle.com/datasets/vochicong/livedoor-news",
  "source_version": "[TO_VERIFY]",
  "download_date": "[TO_FILL]",
  "source_filename": "[TO_VERIFY]",
  "sha256": "[TO_FILL]",
  "rows": "[TO_FILL]",
  "columns": ["[TO_VERIFY]"],
  "number_of_classes": "[TO_FILL]",
  "label_mapping": "[TO_FILL]",
  "license_notes": "[TO_VERIFY]",
  "exclusions": "[TO_FILL]"
}
```

**Không** ghi số lượng bài 7.367 vào mục `rows` chỉ vì nó là quy mô corpus gốc.

## 3.8. Các bảng/hình bắt buộc của chương 3

- **Table 3.1:** Nguồn dataset, phiên bản, phương thức tải, số mẫu, số lớp.
- **Table 3.2:** Data dictionary thực tế với missing%, dtype, ví dụ giá trị đã được phép trình bày.
- **Table 3.3:** Data quality issues và quyết định xử lý.
- **Figure 3.1:** Class distribution (count, percent).
- **Figure 3.2:** Title/body length theo class (box/violin, log scale nếu lệch nhiều).
- **Figure 3.3:** Tỷ lệ trùng/near duplicate theo class.
- **Figure 3.4:** Heatmap hoặc bảng top association của feature ứng viên, phải nêu rõ đây chưa phải bằng chứng shortcut.
- **Figure 3.5 (nếu metadata đủ):** Distribution theo thời gian, theo category.

## 3.9. Câu kết chương 3 — khuôn điền sau EDA

> "After auditing [N] documents, we found that [AUDIT_FACT_1] and [AUDIT_FACT_2]. The published category labels represent [LABEL_MEANING]. The data preprocessing protocol addresses [VERIFIED_ISSUE], while preserving [SEMANTIC_CONTENT_CONDITION]. These observations motivate the controlled experiments in Chapter 4."

Nếu chưa phát hiện artifact có ý nghĩa, thay bằng kết luận trung thực và không ép câu chuyện 'dataset lỗi'.

---

# CHƯƠNG 4. METHODOLOGY — THIẾT KẾ THÍ NGHIỆM CÓ KIỂM SOÁT

## 4.1. Formal task setup

Với tập \(D=\{(x_i,y_i,m_i)\}_{i=1}^{N}\):

- \(x_i\) là một hoặc nhiều trường văn bản tiếng Nhật (`title`,`body`).
- \(y_i\) là **published category** trong tập \(\mathcal{Y}\) có \(K\) nhãn thực tế.
- \(m_i\) là metadata **không được đưa trực tiếp vào classifier** (URL, filename, ngày, ID, group).
- \(f_\theta(x_i)=\hat y_i\) là bộ phân loại.
- \(T(x_i)\) là phép biến đổi giữ nguyên nhãn, **chỉ hợp lệ nếu đã kiểm tra rằng không xóa thông tin cần thiết**.
- \(e_i=1\) nếu tài liệu chứa marker đủ điều kiện biến đổi; \(e_i=0\) nếu không.

Thí nghiệm kiểm tra đồng thời chất lượng \(f_\theta(x)\) và hành vi khi đưa vào \(f_\theta(T(x))\).

## 4.2. Pre-registration of evaluation choices

Để tránh chạy xong rồi chọn metric làm đẹp kết quả, nhóm thống nhất trước:

1. **Macro-F1 (primary predictive metric)** trên held-out original test.
2. **Paired Robustness Gap / ΔMacro-F1 (primary robustness diagnostic)** giữa original test và transformed test trên cùng các article ID.
3. **Eligible Flip Rate + Correct-to-Wrong Rate + Wrong-to-Correct Rate** tính trên subset thực sự có biến đổi.
4. **Worst-Class Recall** và per-class F1 để phát hiện lớp bị bỏ lại.
5. **Chi phí/tốc độ** nếu so sánh Sudachi/embedding; **Brier/ECE/AURC optional** khi đã có xác suất hợp lệ.
6. Quy trình test, marker selection và lựa chọn hyperparameter được khóa trước final test.

Không xây 'chỉ số tổng hợp' tùy tiện rồi điều chỉnh trọng số dựa vào test. Nếu đề xuất metric nghiên cứu mới, phải nói rõ **custom descriptive diagnostic**, cách tính, giới hạn và mục đích, không tuyên bố đây là metric chuẩn quốc tế.

## 4.3. Data split: reproducible & leakage-safe

**Mặc định đề xuất:** 70% train, 15% validation, 15% final test; tỷ lệ điều chỉnh nếu có group lớn hoặc lớp quá ít, nhưng phải ghi trước khi chạy.

- Nếu không có near duplicate: stratified split theo nhãn kèm seed cố định có thể hợp lệ.
- Nếu có near duplicate: group-aware stratification hoặc group-aware hold-out là ưu tiên; xác minh giao rỗng của group ID giữa các split.
- Không học vocabulary, IDF, bộ chọn feature, marker list theo nhãn hoặc calibration trên test.
- Validation dùng chọn `C`, `ngram_range`, text field, Sudachi mode, intervention rules; test chỉ đánh giá cuối.
- Có thể dùng CV *bên trong training* để tăng tính ổn định của lựa chọn; nếu dùng nhiều seeds cho variance phải duy trì quy trình không peek test.
- Nếu thử temporal hold-out, coi là **secondary analysis** vì không nên thay đổi primary test sau khi nhìn điểm.

**Invariants phải assert:** `article_id` unique hoặc nhóm duplicate hợp lệ; `train_group ∩ val_group = ∅`, `train_group ∩ test_group = ∅`, `val_group ∩ test_group = ∅`; `set(actual_labels)==expected_labels`; X,y alignment; `category`/`url` không đi vào feature pipeline.

## 4.4. Preprocessing protocol — từ tối thiểu đến có mục tiêu

### P0 — Preservation

Giữ `title_raw`, `body_raw` và ID bất biến để có thể truy hồi; không ghi đè file gốc. Sau xử lý phải kiểm tra `title/body` không chuyển thành rỗng ngoài ý muốn.

### P1 — Minimal normalization (primary baseline)

- Chuẩn hóa line ending, chuẩn hóa Unicode NFC nếu phù hợp và đã kiểm tra ví dụ; ghi rõ nếu dùng NFKC vì có thể thay đổi ký hiệu/khoảng cách.
- Loại ký tự điều khiển không thuộc nội dung.
- Không mặc định xóa hết punctuation, Katakana, Kanji, chữ số, URL trong body, tên riêng; đây đều có thể mang thông tin.
- Tùy chọn loại HTML tags **thực sự còn sót**, nhưng phải giữ văn bản nhìn thấy được và kiểm tra mẫu.
- Tách `title` và `body`, không nối bằng category/URL; dùng separator cố định nếu kết hợp.

### P2 — Targeted marker masking (treatment)

**Marker candidate identification trên TRAIN:**

1. Khai phá các mẫu văn bản lặp lại có tính biên tập: chuỗi gần đầu/cuối, tên kênh, các đoạn giới thiệu lặp.
2. Kiểm tra bằng người đọc rằng marker không chứa thông tin thiết yếu cho nghĩa bài và việc loại bỏ không đổi published category.
3. Ghi marker list, regex, loại marker, ví dụ phát hiện, số mẫu và false-match count trên train/val.
4. Khóa marker list và quy tắc che dấu **trước** test. Không thêm marker sau khi xem lỗi test.
5. Thực hiện che dấu bằng **một token đặc biệt nhất quán** (`[EDITORIAL_REMOVED]`) hoặc xóa có kiểm soát; chọn một cách từ validation và dùng đồng nhất. Cần tránh token mới trở thành dấu hiệu lớp; nếu dùng placeholder, cân nhắc placeholder giống nhau cho mọi category, không chứa tên kênh.
6. Kiểm tra tỷ lệ văn bản bị xóa và không làm trống nội dung chính; log `removed_char_count`, `mask_applied` theo document ID.

**Điều kiện đạo đức học thuật:** Không gọi 'spurious' khi chỉ thấy feature tương quan mạnh; mục tiêu stress test là can thiệp **semantics-preserving**, không phải xóa những từ thực sự quan trọng để làm giảm F1.

### P3 — Control perturbation (nếu có thể thiết kế hợp lệ)

Để chứng minh hiệu ứng không đơn giản do text ngắn đi hoặc token `[REMOVED]` xuất hiện, cân nhắc nhóm đối chứng: che dấu một mẫu *không liên quan category và không thiết yếu* với tần suất/độ dài tương xứng, hoặc chuẩn hóa whitespace/punctuation không đổi nghĩa. Các phép đối chứng phải được xác minh giống như treatment; không được xóa ngẫu nhiên từ nội dung có thể làm đổi nghĩa.

### P4 — Tokenization

- **Char n-grams:** trực tiếp trên văn bản đã chuẩn hóa; `ngram_range=(2,4)` là điểm xuất phát, không phải tối ưu mặc định.
- **Sudachi tokenization:** dùng SudachiPy với phiên bản dictionary được khóa; thử A/B/C khi phù hợp. Cần cân nhắc giữ dạng surface hay normalized form; chỉ thay đổi một yếu tố mỗi thí nghiệm.
- Độ dài n-gram, `min_df`, `max_df` và dictionary được chọn trên train/validation; không fit vectorizer lên toàn bộ tập trước khi split.

## 4.5. Model ladder — chọn mô hình đúng với câu hỏi

| Model/representation | Vai trò | Tại sao chọn |
|---|---|---|
| DummyClassifier (most frequent) | Sanity-check baseline | Nếu mô hình chính không vượt baseline, các kết luận về feature khó thuyết phục |
| `TfidfVectorizer(analyzer='char', ngram_range=(2,4)) + LinearSVC(C=1.0)` | **Main controlled baseline** | Đơn giản, mạnh, hệ số feature có thể phân tích |
| Sudachi word TF-IDF + LinearSVC | Tokenization ablation | Cùng classifier để cô lập tác động cách phân đoạn từ |
| TF-IDF + LogisticRegression | Optional secondary linear control | Kiểm tra quan sát có phụ thuộc SVM không; dự đoán xác suất thô có thể cần calibration |
| Frozen Japanese BERT embeddings + LogisticRegression | Optional contextual control | Kiểm tra representation ngữ cảnh; cần đủ nguồn lực |
| Fine-tuning Japanese BERT | Stretch goal only | Chỉ làm nếu câu hỏi bổ sung rõ và baseline/data audit hoàn tất |

**Không mặc định dùng Random Forest cho văn bản thưa có từ vựng lớn** chỉ vì 'phải so sánh nhiều model'. Mô hình là công cụ giải thích hiện tượng, không phải mục tiêu số lượng thuật toán.

### 4.5.1. Hyperparameter search plan

| Nhóm | Candidate ban đầu | Kỳ vọng tác động | Quy tắc quyết định |
|---|---|---|---|
| Char TF-IDF | `(2,3)`, `(2,4)`, `(3,5)` | Ký tự gần vs rộng hơn | Chọn validation Macro-F1, kiểm tra độ ổn định |
| Word TF-IDF | Sudachi A, B, C | Độ lớn đơn vị từ | Báo cả per-class F1 và feature examples |
| TF-IDF | `min_df` 2/3/5; `max_df` 0.95/1.0 | Bỏ từ quá hiếm/quá phổ biến | Tuning train/val, tuyệt đối không nhìn test |
| LinearSVC | `C` 0.1/1/10 | Bias–variance, regularization | Chọn trước khi stress test final |
| Input | title; body; title+body | Đóng góp từng column | Giữ model constant; báo paired difference |

Grid có thể thu hẹp sau khi kiểm tra số mẫu; không cần chạy full Cartesian grid nếu không trả lời RQ. Lưu cấu hình và seed chính xác trong log.

## 4.6. Experimental matrix — các vòng E0 đến E5

### E0 — Data integrity & dummy baseline

**RQ:** Điều kiện tối thiểu có đạt được không?  
**Giữ cố định:** nhãn, split, chính sách dữ liệu.  
**Đầu ra:** dataset manifest, missing/duplicate report, Dummy accuracy/F1, class prior.  
**Quy tắc:** Nếu dữ liệu lỗi, sửa audit trước khi mô hình hóa.

### E1 — Main baseline

**RQ:** Chỉ dùng char n-grams + linear model đạt được gì?  
**Thiết lập:** text chính `[TO_DECIDE_ON_VAL]`; char TF-IDF+LinearSVC; CV ở training.  
**Đầu ra:** validation Macro-F1, per-class F1, confusion matrix, 20 feature có weight lớn nhất/nhỏ nhất cho từng class, ví dụ false positive/negative.  
**Kết luận được:** mô hình đã học các liên hệ dự đoán trong tập hiện có.  
**Chưa kết luận được:** mô hình đã dựa vào semantic content hay shortcut.

### E2 — Input field ablation

**RQ2:** `title` vs `body` vs concat; thử cùng model, same split, same vocabulary fitting procedure.  
**Đầu ra:** 3 hàng result table, per-class changes, hiệu năng theo phân vị độ dài.  
**Điều cần lý giải:** thêm body có cải thiện cho mọi lớp không, có bài nào từ đúng→sai? Nếu có cần đọc mẫu, kiểm tra các từ đặc trưng.

### E3 — Representation & feature audit

**RQ1–RQ2:** Giữ input/split/classifier để thử char n-gram và Sudachi tokenization. Kết hợp top coefficients + prevalence + human validation để xác định marker candidates.  
**Đầu ra:** bảng feature candidates có loại `semantic/editorial/uncertain`; số mẫu mỗi candidate, vị trí trong văn bản, mức độ nhầm lớp.  
**Điều kiện dừng:** chỉ tiếp tục E4 nếu có marker không thiết yếu được xác minh đủ số lượng. Nếu không, không bịa marker; chuyển sang thảo luận kết quả âm tính và đánh giá uncertainty/ablation.

### E4 — Paired marker-removal stress test

**RQ3:** Freeze model từ E1/E3. Tạo bản `X_test_stress=T(X_test)` bằng quy tắc đã khóa. Mỗi tài liệu dùng cùng ID, cùng nhãn.  
**Đầu ra:** original/stress Macro-F1, eligible subset size, eligible flip rate, C→W/W→C, per-class impact, ví dụ 10–20 cặp gốc/đã che dấu, CIs.  
**Kiểm chứng:** Nếu marker chỉ có ở một vài lớp hoặc một nhóm nguồn, báo số lượng support và phạm vi áp dụng. Không lấy mẫu không bị biến đổi để kết luận 'robustness tốt'.

### E5 — Targeted mitigation + four-cell evaluation

**RQ4:** Huấn luyện mô hình `f_A` trên train original; `f_B` trên train masked (quy tắc giống E4). Giữ cùng biểu diễn, classifier, số mẫu, split, và **chọn hyperparameters trước** để tránh confounding. Đánh giá cả hai trên original test và transformed test.

| Training → / Evaluation ↓ | Test original | Test transformed |
|---|---|---|
| **Train original** | `F_AO` `[RESULT_PENDING]` | `F_AT` `[RESULT_PENDING]` |
| **Train masked** | `F_BO` `[RESULT_PENDING]` | `F_BT` `[RESULT_PENDING]` |

**Câu hỏi chính:** `F_AO - F_AT` so với `F_BO - F_BT` (chênh lệch *robustness gap*), cùng trade-off `F_BO - F_AO` trên dữ liệu gốc.  
**Cảnh báo:** mô hình B có điểm giảm ít chỉ vì đã yếu từ đầu thì chưa đủ để gọi là 'tốt'; phải báo F1 tuyệt đối và lớp bị ảnh hưởng. Không giả định tất cả gap đều dương.

### E6 — Optional extensions, không bắt buộc

- Frozen Japanese BERT embeddings + Logistic Regression, chỉ nếu E0–E5 đã hoàn tất.
- Model calibration và *selective prediction* khi có đề xuất người dùng nhận diện trường hợp cần kiểm tra thủ công.
- Time-based split / external domain evaluation nếu có metadata và dữ liệu bổ sung đủ chuẩn.

## 4.7. Tư duy nhân quả có giới hạn

Paired stress test tạo ra **bằng chứng nhạy cảm đối với một thao tác xác định**, không chứng minh causal mechanism phổ quát. Nếu can thiệp không giữ được ý nghĩa, kiểm định có thể đo sự mất thông tin chứ không phải shortcut. Đối chứng và audit thay đổi là một phần bắt buộc để diễn giải thận trọng.

## 4.8. Khung đánh giá định tính (human annotation rubric)

| Câu hỏi | Có/Không/Chưa rõ | Hành động |
|---|---|---|
| Đoạn bị xóa có phải tên kênh, credit/footer hoặc boilerplate? | [TO_FILL] | Giữ danh sách bằng chứng |
| Nếu xóa đoạn đó, ý chính bài báo có thay đổi không? | [TO_FILL] | Nếu **có**: loại khỏi marker list |
| Có đổi thực thể, phạm vi sự kiện, thời gian hoặc thông tin nội dung không? | [TO_FILL] | Nếu **có**: loại khỏi stress set |
| Marker có mặt ở nhiều lớp không, hay hoàn toàn chỉ ở một lớp? | [TO_FILL] | Báo class coverage trước khi diễn giải |
| Hai người đánh giá có đồng thuận không? | [TO_FILL] | Ghi disagreement, dùng quy tắc thận trọng |

Nên tổ chức kiểm tra 20–30 ví dụ ứng viên trước và 10–20 ví dụ bị che dấu sau mỗi bản sửa, trong phạm vi đủ nguồn lực. Các con số này là **đề xuất quy trình**, không phải yêu cầu bắt buộc của nguồn học thuật.

## 4.9. Sản phẩm kết thúc chương 4

- Sơ đồ pipeline và experiment matrix đã chốt.  
- Bảng invariants chống leakage, split log, seed và model configurations.  
- Định nghĩa mask rule có ví dụ hợp lệ và các ví dụ không được mask.  
- RQ–experiment–metric mapping và kế hoạch uncertainty.  
- Quyết định rõ optional vs required, không chạy lạc đề.

---
# CHƯƠNG 5. EVALUATION FRAMEWORK — METRICS, ROBUSTNESS & STATISTICAL VALIDITY

> **Điểm mới của chương này:** Không chỉ đánh giá *mô hình đúng bao nhiêu*, mà còn đánh giá *dự đoán thay đổi thế nào khi loại bỏ tín hiệu không thiết yếu*, *những thay đổi có làm lỗi tăng không* và *lớp nào bị ảnh hưởng*. Các tên như **Eligible Flip Rate**, **Net Harm Rate** và **Shortcut Reliance Delta** dưới đây là **các chỉ số chẩn đoán do nhóm định nghĩa minh bạch cho thí nghiệm**, không được nói là metric chuẩn đã được kiểm chứng rộng rãi.

## 5.1. Chọn metric từ bài toán, không chọn sau khi thấy kết quả

Hai mục tiêu không nên trộn lẫn:

**(A) Predictive quality:** Một tài liệu mới có được gán đúng **chuyên mục xuất bản** không?  
→ **Macro-F1 (primary); per-class precision/recall/F1; Balanced Accuracy; Worst-Class Recall.**

**(B) Reliability under valid transformation:** Khi chỉ bỏ marker biên tập, cùng bài có thay đổi dự đoán không và thay đổi đó có đúng/sai?  
→ **Paired Robustness Gap; Eligible Flip Rate; Correct-to-Wrong; Wrong-to-Correct; Net Harm; Difference-in-Gaps.**

**(C) Optional operational reliability:** Khi mô hình ít tự tin, có nên chuyển bài cho người kiểm tra không?  
→ **Risk–Coverage / AURC, coverage at target risk**, cần điểm tin cậy được thiết kế và xác nhận.

**(D) Optional probability quality:** Khi nói 90% tin, xác suất có đáng tin không?  
→ **Multiclass Brier Score; Expected Calibration Error (ECE)**, cần mô hình dự đoán probability đã hiệu chỉnh.

Chỉ số C/D **không thay thế** A/B. Một mô hình không đổi dự đoán khi bị stress có thể đang luôn đoán sai; một mô hình rất 'tự tin' chưa chắc chính xác.

## 5.2. Các metric phân loại chuẩn

### 5.2.1. Accuracy (secondary, không dùng đơn độc)

\[
\mathrm{Accuracy}=\frac{\sum_{i=1}^{N}\mathbf{1}(y_i=\hat y_i)}{N}.
\]

Đọc được bằng tỷ lệ đúng toàn tập, nhưng dễ bị lớp đông che lấp lớp ít. Ví dụ lớp A chiếm 80% thì mô hình luôn chọn A đã có accuracy 80%. Không kết luận 'tốt' chỉ từ một số.

### 5.2.2. Precision, Recall, F1 cho từng lớp

Mỗi lớp \(k\) được coi là positive trong one-vs-rest:

\[
P_k=\frac{TP_k}{TP_k+FP_k},\qquad
R_k=\frac{TP_k}{TP_k+FN_k},\qquad
F1_k=\frac{2P_kR_k}{P_k+R_k}.
\]

Nếu mẫu số bằng 0, khai báo chính sách `zero_division=0` và ghi rõ; không dùng một quy ước ngầm giữa các lần chạy.

### 5.2.3. Macro-F1 — PRIMARY PREDICTIVE METRIC

\[
\boxed{\mathrm{MacroF1}=\frac{1}{K}\sum_{k=1}^{K} F1_k}
\]

**Ưu điểm:** Quan tâm cân đối giữa các lớp; phản ánh cả precision lẫn recall.  
**Hạn chế:** Có thể biến động mạnh khi lớp support rất ít; không nói riêng sai do marker hay sai do ranh giới nhãn giao nhau; cách tính là **trung bình F1 của từng lớp**, không phải F1 của precision macro và recall macro.  
**Khai báo:** tính trên danh sách nhãn cố định của phiên bản dataset, với `labels=class_order`, `average='macro'`, báo cùng per-class support.

### 5.2.4. Balanced Accuracy — metric thay thế/bổ sung

\[
\mathrm{BalancedAccuracy}=\frac{1}{K}\sum_{k=1}^{K} R_k.
\]

Về cơ bản là **macro recall** [7]. Hữu ích khi nhóm muốn biết mỗi category được bao phủ đến đâu. Có thể chọn Balanced Accuracy làm **primary alternative trong một bài toán có ưu tiên tránh bỏ sót lớp**, nhưng với đề tài hiện tại, Macro-F1 vẫn phù hợp hơn vì false positives giữa các kênh cũng đáng quan tâm.

### 5.2.5. Worst-Class Recall — phát hiện một lớp bị bỏ lại

\[
\mathrm{WCR}=\min_{k\in\mathcal{Y}} R_k.
\]

Đây là phép tổng hợp đơn giản từ recall từng lớp, không phải thuật toán mới. Nó cho biết lớp có recall thấp nhất. **Ví dụ minh họa**: Macro-F1 0.90 nhưng WCR 0.55 nghĩa là ít nhất một lớp vẫn bỏ sót nhiều mẫu. WCR nhiễu nếu lớp rất nhỏ; luôn báo `support` và CI/per-class result.

### 5.2.6. Confusion Matrix + Class-Pair Error Rate

Với \(C_{ij}=\#\{y=i,\hat y=j\}\), một hàng thể hiện nhãn thật, một cột nhãn dự đoán. Tập trung vào cặp như `it-life-hack` vs `smax` **nếu thực tế confusion matrix cho thấy** nhiều lỗi ở cặp đó.

Một chỉ số thăm dò:

\[
\mathrm{PairConfusion}(a,b)=\frac{C_{ab}+C_{ba}}{n_a+n_b}.
\]

Chỉ số tự định nghĩa để mô tả cặp nhầm, không chứng minh hai nhóm ngữ nghĩa giống nhau. Nên trình bày cả \(C_{ab}\), \(C_{ba}\), support; số tổng hợp chỉ hỗ trợ so sánh.

## 5.3. Các metric nghiên cứu về robustness (trọng tâm của BTL)

### 5.3.1. Paired Robustness Gap (PRG; ΔMacro-F1)

Với cùng mô hình \(f\), cùng test ID và cùng nhãn \(y\):

\[
\boxed{\mathrm{PRG}(f)=\mathrm{MacroF1}(y,f(X))-\mathrm{MacroF1}(y,f(T(X)))}
\]

- PRG **dương:** performance giảm khi che dấu marker.
- PRG **bằng 0:** không quan sát được thay đổi tổng thể ở Macro-F1; vẫn có thể nhiều dự đoán đổi nhãn nhưng triệt tiêu nhau.
- PRG **âm:** performance tăng sau che dấu.
- **Đơn vị:** điểm F1 tuyệt đối, ví dụ 0.05 = 5 điểm phần trăm F1, **không** phải mức giảm tương đối 5%.
- Luôn báo **F1 clean** và **F1 stressed**; chỉ PRG không đủ, vì mô hình yếu có thể có gap nhỏ.
- Không gọi PRG là 'robustness chung' — chỉ stress với loại marker và quy tắc đã kiểm chứng.

### 5.3.2. Eligible Prediction Flip Rate (EFR) — chỉ tính bài thực sự bị can thiệp

Đặt \(E=\{i:T(x_i)\ne x_i\}\), \(n_E=|E|\). Khi \(n_E>0\):

\[
\boxed{\mathrm{EFR}=\frac{1}{n_E}\sum_{i\in E}\mathbf{1}\left[f(x_i)\ne f(T(x_i))\right]}
\]

**Lý do cần metric này:** Nếu trong 1.000 bài test chỉ 100 bài có marker, 80/100 bài bị đổi dự đoán nhưng đo trên toàn bộ test sẽ chỉ là 8%; phép đo toàn bộ tạo ảo giác mô hình rất ổn định. **EFR = 80% trên các bài thực sự bị ảnh hưởng** mô tả đúng phạm vi.  
**Giới hạn:** EFR không biết nhãn mới đúng hay sai. Phải xem đồng thời C→W và W→C. Nếu \(n_E=0\), metric **undefined**, báo NA chứ không ghi 0.

### 5.3.3. Correct-to-Wrong Rate (CWR) và Wrong-to-Correct Rate (WCR⁺)

Để tránh nhầm với **Worst-Class Recall**, trong bảng kết quả gọi metric thứ hai là `W2C`:

\[
\mathrm{C2W}=\frac{1}{n_E}\sum_{i\in E}\mathbf{1}\big[f(x_i)=y_i\;\land\;f(T(x_i))\ne y_i\big]
\]

\[
\mathrm{W2C}=\frac{1}{n_E}\sum_{i\in E}\mathbf{1}\big[f(x_i)\ne y_i\;\land\;f(T(x_i))=y_i\big]
\]

**C2W:** Ban đầu đúng nhưng sau che dấu lại sai.  
**W2C:** Ban đầu sai nhưng sau che dấu lại đúng.  
**Giới hạn:** Mô hình có thể đổi từ nhãn sai A sang nhãn sai B; cả C2W và W2C đều không ghi nhận điều này, nhưng EFR có.

**Không được dùng mẫu số là số bài đã đúng ban đầu nếu tên metric là 'tỷ lệ trên bài bị can thiệp'**. Nếu muốn đo *conditional on originally correct* thì định nghĩa riêng:

\[
\mathrm{C2W\_conditional}=\frac{\#\{i\in E:f(x_i)=y_i,\;f(T(x_i))\ne y_i\}}{\#\{i\in E:f(x_i)=y_i\}}.
\]

Báo rõ mẫu số để không đưa hai số phần trăm không tương thích vào cùng bảng.

### 5.3.4. Net Harm Rate (NHR) — **custom diagnostic**

\[
\boxed{\mathrm{NHR}=\mathrm{C2W}-\mathrm{W2C}}
\]

Ở đây NHR là mức **tăng tỷ lệ lỗi ròng** trên tập eligible do phép biến đổi gây ra. Với cùng tập E và cùng nhãn, NHR bằng `Accuracy(original on E) − Accuracy(stressed on E)`. Đây là **đồng nhất thức có thể kiểm tra bằng code**, không phải phát minh mới.

- NHR > 0: biến đổi tạo tác hại ròng trên nhóm bị can thiệp.
- NHR < 0: biến đổi giúp sửa lỗi ròng.
- NHR = 0: số đúng→sai bằng sai→đúng, **không** đồng nghĩa không có thay đổi; xem EFR.

**Ví dụ giả định:** 100 eligible, 24 bài C→W, 9 bài W→C, 8 bài đổi từ nhãn sai sang nhãn sai khác. EFR = (24+9+8)/100 = 41%; NHR = (24−9)/100 = 15 điểm phần trăm. Có thể nói mô hình thay đổi dự đoán trên 41% bài được biến đổi, và độ chính xác ròng giảm 15 điểm trên nhóm đó. **Không phải số liệu Livedoor thực tế.**

### 5.3.5. Per-Class Robustness Degradation

Đối với từng nhãn \(k\), tính recall trước/sau trên **cùng các bài thật thuộc lớp \(k\)**:

\[
\Delta R_k=R_k^{\mathrm{orig}}-R_k^{\mathrm{stress}}.
\]

Nếu marker chỉ xuất hiện ở một subset, báo cả **eligible class support** và mức thay đổi trên phần đủ điều kiện. Khi \(n_{E,k}\) quá nhỏ, kết luận phải giới hạn và kèm CI rộng; không xếp hạng lớp dựa trên 2–3 bài.

### 5.3.6. Shortcut Reliance Delta (SRD) — **custom comparison diagnostic**

Với mô hình A train trên text gốc và mô hình B train trên text đã che dấu theo cùng rule:

\[
\mathrm{PRG}_A=F_{AO}-F_{AT},\qquad
\mathrm{PRG}_B=F_{BO}-F_{BT}
\]

\[
\boxed{\mathrm{SRD}=\mathrm{PRG}_A-\mathrm{PRG}_B.}
\]

`SRD > 0` nghĩa là **gap của B nhỏ hơn A**, theo phép biến đổi đã định nghĩa. Không đồng nghĩa B tốt hơn tổng thể. Báo cùng **clean performance cost**:

\[
\mathrm{CleanCost}=F_{AO}-F_{BO}.
\]

**Ví dụ giả định:** A: 0.95→0.79 (gap 0.16); B: 0.92→0.90 (gap 0.02). Khi đó SRD = 0.14 điểm F1; CleanCost = 0.03 điểm F1. B giảm 3 điểm Macro-F1 gốc nhưng có gap nhỏ hơn 14 điểm. Nếu B không giữ được F1 trên các nhóm quan trọng, không được gắn nhãn 'cải thiện toàn diện'.

**Điều kiện:** marker set không được chọn lại riêng cho A và B; giữ cùng test IDs, cùng transform rule. SRD là hiệu số giữa hai gap, **không phải causal difference-in-differences của một thí nghiệm quan sát xã hội**; tránh diễn giải nhân quả quá mức.

### 5.3.7. Robustness Retention Ratio (RRR) — **chỉ số phụ tùy chọn**

\[
\mathrm{RRR}=\frac{F_{\mathrm{stress}}}{F_{\mathrm{original}}}\quad \text{nếu }F_{\mathrm{original}}>0.
\]

Dễ truyền đạt phần chất lượng còn giữ sau stress nhưng **có thể thưởng nhầm mô hình yếu**; không dùng đơn độc, và nếu F1 stress tăng thì RRR > 1 là bình thường. PRG tuyệt đối và bộ C2W/W2C vẫn là metric được ưu tiên.

## 5.4. Metrics 'sáng tạo hơn' nhưng có cơ sở học thuật — optional

### 5.4.1. Risk–Coverage Curve & Area Under Risk–Coverage Curve (AURC)

Nếu hệ thống được phép **từ chối tự động gán nhãn** cho các bài mà mô hình ít chắc chắn, ta không còn chỉ hỏi 'accuracy bao nhiêu', mà hỏi:

> Nếu chỉ cho mô hình tự động xử lý 70% bài có điểm tin cậy cao nhất, tỷ lệ sai còn lại bao nhiêu? Cần chuyển bao nhiêu bài cho con người kiểm tra?

Đặt `coverage(c)` là tỷ lệ bài được tự động dự đoán khi đặt threshold; `risk(c)` là tỷ lệ sai trong các bài được nhận. AURC là diện tích dưới đường risk–coverage [8]. **AURC thấp hơn là tốt hơn**, nhưng phụ thuộc cả quality gốc và thứ tự sắp xếp theo độ tin cậy.

**Điều kiện triển khai:** Cần score có thể xếp hạng trường hợp đáng tin; nếu báo xác suất phải calibration. `LinearSVC.decision_function` cho margin/score, **không phải xác suất 0–1**. Nếu muốn xác suất, sử dụng `CalibratedClassifierCV` fit trên train theo CV nội bộ, sau đó đánh giá calibration/abstention trên validation và test.

**Khi nào nên đưa vào report?** Khi nhóm muốn phát triển một ứng dụng semi-automatic news categorization với human review. Nếu đề tài chỉ nghiên cứu marker reliance, đây là phần mở rộng, không ép thêm.

### 5.4.2. Multiclass Brier Score

Với xác suất dự báo \(p_{ik}\) và one-hot label \(z_{ik}\):

\[
\mathrm{BS}=\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K}(p_{ik}-z_{ik})^2.
\]

- Thấp hơn là tốt hơn, với định nghĩa multiclass chuẩn thuộc khoảng [0,2].
- Dùng để đánh giá chất lượng **probabilistic prediction**, không chỉ thứ tự nhãn.
- Không tính bằng output `decision_function` của LinearSVC như thể đó là xác suất.
- Cần báo calibration method + CV setup. Brier vừa phản ánh calibration vừa phản ánh discrimination, **không được nói thấp hơn chứng minh calibration tốt hơn riêng rẽ** [7].

### 5.4.3. Expected Calibration Error (ECE)

Định nghĩa minh họa top-label ECE chia các confidence \(\hat p_i=\max_k p_{ik}\) thành M bins:

\[
\mathrm{ECE}=\sum_{b=1}^{M}\frac{|B_b|}{N}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|.
\]

- Thấp hơn là tốt hơn **theo lựa chọn bin**.
- Chỉ số nhạy với số bins, nhỏ mẫu và cách ước lượng; có thể cho kết luận khác nếu đổi bins.
- Nên báo reliability diagram và cùng Brier/log loss, không chỉ ECE một con số.
- Dùng nếu mục tiêu nghiên cứu có câu hỏi xác suất 'khi mô hình báo chắc chắn'. Nếu không, không cần.

### 5.4.4. Feature attribution concentration — exploratory only

Nếu nhóm muốn biết mô hình có dồn weight vào một số marker, có thể báo:

\[
\mathrm{MarkerTopKShare}(k)=\frac{\#\{\text{marker features trong top-}K\text{ positive coefficients của lớp }k\}}{K}.
\]

Chỉ số **tự xây để mô tả ranking**, có thể thay đổi theo `K`, đặc biệt khi n-gram overlap hoặc feature tương quan mạnh. Không chứng minh causal reliance; chỉ dùng để **chọn candidate** rồi kiểm chứng bằng perturbation. **Không dùng làm headline metric.**

## 5.5. Tại sao không chọn ROC-AUC/PR-AUC hoặc BLEU/ROUGE làm trọng tâm?

- **ROC-AUC/PR-AUC** có thể dùng cho multiclass theo one-vs-rest nếu có scores phù hợp, nhưng không trực tiếp trả lời câu hỏi marker removal và nặng về ranking, nên không phải headline metric.
- **BLEU/ROUGE** đo những mục tiêu liên quan dịch/tóm tắt sinh văn bản; **không phù hợp** với task phân loại nhãn chuyên mục.
- **Silhouette score** dành cho clustering không nhãn; không áp dụng để đánh giá nhãn thật của supervised classifier.
- **Perplexity** đánh giá language modeling, không thay thế khả năng phân loại.

## 5.6. Thứ tự ưu tiên metric — chốt trước thực nghiệm

| Tầng | Chỉ số | Dùng trong quyết định chính? | Yêu cầu |
|---|---|---|---|
| **P1** | **Macro-F1 clean** | Có | Cùng nhãn, cùng held-out test |
| **P1** | **Paired Robustness Gap** | Có, cho RQ3/RQ4 | Cùng article IDs, marker giữ nguyên nhãn |
| **P2** | **EFR, C2W, W2C, NHR** | Có, giải thích robustness | Tập eligible thực sự bị biến đổi |
| **P2** | **Per-class F1, Worst-Class Recall** | Có, công bằng theo lớp | Support theo lớp + confusion matrix |
| P2 | **SRD + CleanCost** | Có, chọn hướng mitigation | 2×2 train/test, cùng perturbation |
| P3 | Balanced Accuracy | Phụ trợ | Khi imbalance đáng kể |
| P3 | Thời gian fit/inference & memory | Phụ trợ, trade-off thực dụng | Cùng hardware, cùng định nghĩa timing |
| P4 | Brier, ECE | Optional | Probability calibration có kiểm tra |
| P4 | Risk–Coverage/AURC | Optional | Có chính sách abstention và confidence đáng tin |

**Quy tắc ra quyết định đề xuất:** Nhóm không tối ưu một weighted score tùy tiện. Lập **Pareto comparison** giữa F1 gốc cao, PRG thấp, C2W thấp và chi phí vừa phải. Một phương án được xem là 'nổi bật' khi có kết quả phù hợp **mục tiêu sử dụng đã công bố**, không phải bằng cách chỉ chọn số đẹp nhất.

## 5.7. Độ bất định, kiểm định và hạn chế của so sánh

### 5.7.1. Paired bootstrap confidence interval

Vì A và B dự đoán trên **cùng article IDs**, hãy lấy mẫu bootstrap có hoàn lại ở cấp **article/document group** (không lấy từng token). Với mỗi bootstrap sample, tính các đại lượng như:

- `F1_AO - F1_BO` (chênh lệch hiệu năng gốc).
- `PRG_A`, `PRG_B`, `SRD`.
- `C2W_A - C2W_B` trên eligible group.

Ví dụ dùng **2.000 lần bootstrap** (đề xuất) và báo percentile 95% CI. Nếu một class quá ít, cân nhắc stratified bootstrap hoặc group-aware bootstrap cùng mô tả rõ; kiểm tra class support và không 'bỏ qua' các replicate xấu chỉ vì chúng không đẹp. Bootstrap không sửa được sai lệch chọn mẫu hay semantic-invalid perturbation.

### 5.7.2. Multiple seeds/cross-validation

- Cố định seed khi debug, chạy một số seed hợp lý cho model/partition variance nếu nguồn lực cho phép.
- So sánh cùng split/metric, không chọn best seed làm kết quả đại diện.
- Nếu đổi train split nhiều lần, mỗi split đều cần quy trình độc lập, và kết quả cuối không được dùng test của split này để chọn marker của split khác.
- Báo `mean ± std` theo runs/folds cùng cách phân chia, không cộng lẫn các F1 đo trên tập khác nhau.
- Không tuyên bố có ý nghĩa thống kê từ khác biệt rất nhỏ mà không cung cấp bất định và kiểm định phù hợp [6].

### 5.7.3. Error taxonomy

Mỗi case study được gắn một hoặc nhiều mã dưới đây trên cơ sở đọc nội dung thực:

| Mã | Tên | Điều quan sát | Không được suy ra ngay |
|---|---|---|---|
| `MARKER_DEP` | Marker dependence candidate | Dự đoán đổi khi chỉ che marker | Không tự kết luận ngữ nghĩa mô hình yếu |
| `CATEGORY_OVERLAP` | Category overlap | Nội dung phù hợp hơn một chuyên mục | Không tự kết luận nhãn gốc sai |
| `TOKEN_BOUNDARY` | Tokenization boundary | Sudachi/char n-gram biểu diễn từ khác nhau | Không mặc định có lỗi tokenizer |
| `TITLE_BODY_CONFLICT` | Text-field conflict | Title-only đúng, concat sai hoặc ngược lại | Cần đọc phân đoạn, không suy từ scores |
| `LONG_ARTICLE` | Long document issue | Hiệu năng khác rõ theo độ dài | Không mặc định truncation nếu SVM không cắt |
| `NEAR_DUP` | Duplicate / leakage risk | Giống bài train | Chưa khẳng định leakage nếu đã group split |
| `OTHER` | Unexplained | Không đủ căn cứ | Ghi minh bạch |

## 5.8. Metric computations — pseudo-code định hướng

```python
from sklearn.metrics import f1_score, recall_score, accuracy_score
import numpy as np

# Input arrays MUST have identical document order and class labels.
y = np.asarray(y_test)
a = np.asarray(pred_orig)
b = np.asarray(pred_masked)
e = np.asarray(eligible_mask, dtype=bool)
class_order = list(all_class_labels)  # fixed in advance

macro_f1_orig = f1_score(y, a, average="macro", labels=class_order, zero_division=0)
macro_f1_mask = f1_score(y, b, average="macro", labels=class_order, zero_division=0)
robustness_gap = macro_f1_orig - macro_f1_mask

if e.sum() > 0:
    flip_rate = np.mean(a[e] != b[e])
    correct_to_wrong = np.mean((a[e] == y[e]) & (b[e] != y[e]))
    wrong_to_correct = np.mean((a[e] != y[e]) & (b[e] == y[e]))
    net_harm = correct_to_wrong - wrong_to_correct
    assert np.isclose(net_harm,
        accuracy_score(y[e], a[e]) - accuracy_score(y[e], b[e]))
else:
    flip_rate = correct_to_wrong = wrong_to_correct = net_harm = float("nan")
```

Đoạn code là **mẫu định nghĩa metric**, không phải notebook hoàn chỉnh. Cần bổ sung kiểm tra `len`, file ID order, index alignment, biến đổi thực sự hợp lệ và test-set isolation.

## 5.9. Bảng minh họa bắt buộc có chú thích 'không phải kết quả thực'

**Ví dụ hoàn toàn giả định để hiểu trade-off, không sử dụng như bảng kết quả khi nộp:**

| Pipeline | Clean Macro-F1 | Stress Macro-F1 | Gap | Eligible Flip | Eligible C2W | Eligible W2C |
|---|---:|---:|---:|---:|---:|---:|
| A: Original train | 0.95 | 0.79 | 0.16 | 0.41 | 0.24 | 0.09 |
| B: Masked train | 0.92 | 0.90 | 0.02 | 0.12 | 0.06 | 0.04 |

Trong ví dụ A: EFR=41%; NHR=24%−9%=15 điểm phần trăm. Trong B: EFR=12%; NHR=2 điểm. Chênh lệch F1 gốc A−B=3 điểm, giảm gap A−B=14 điểm. Các kết luận **chỉ có ý nghĩa nếu** (i) marker giữ nguyên nghĩa, (ii) số mẫu eligible đủ, (iii) cùng split, (iv) chênh lệch có CI phù hợp, và (v) không có lớp bị hy sinh quá mức.

## 5.10. Sản phẩm cuối chương 5

- Phân biệt clean predictive quality, behavioral robustness, optional confidence/calibration.
- Bảng metric definition, hướng tốt/xấu, mẫu số, tập đánh giá, điều kiện hợp lệ.
- Định nghĩa cụ thể công thức của mọi custom diagnostic.
- Quy trình CI/seed/fold, không tính metric trên các sample lệch thứ tự.
- Bảng template điền kết quả ở chương 6.

---
# CHƯƠNG 6. RESULTS, ERROR ANALYSIS & DISCUSSION — CÁCH VIẾT SAU KHI CHẠY

> **CHƯA CÓ KẾT QUẢ THẬT.** Chương này là một **report skeleton có định nghĩa nội dung rõ**. Mọi bảng dùng `[RESULT_PENDING]`; không được dùng số minh họa ở chương 5 khi viết report nộp. Khi có thí nghiệm, điền số từ `experiment_results.csv`, dẫn figures/log tương ứng và chỉ viết điều thật sự được hỗ trợ.

## 6.1. Dataset audit results

**Yêu cầu báo cáo:** số bài được nạp; số bị bỏ; số lớp; lệch phân bố; missing/duplicate/HTML/marker; vì sao giữ hoặc loại từng nhóm mẫu; số nhóm near-duplicate trước và sau split.

| Result | Actual value | Diễn giải cần viết |
|---|---|---|
| Raw records | `[RESULT_PENDING]` | Dataset nào, phiên bản nào, tại sao số này khác 7.367 nếu có |
| Valid records | `[RESULT_PENDING]` | Quy tắc loại/tái tạo văn bản |
| Number of labels | `[RESULT_PENDING]` | 4 hay 9 hay cấu hình khác; tên tất cả nhãn |
| Missing title/body | `[RESULT_PENDING]` | Liệu input ablation có bị ảnh hưởng không |
| Exact duplicates | `[RESULT_PENDING]` | Chia group xử lý thế nào |
| Near-duplicate groups | `[RESULT_PENDING]` | Cách xác thực threshold và group-split |
| Marker-bearing articles | `[RESULT_PENDING]` | Có đủ eligible sample cho E4–E5 không |

**Câu hỏi cần trả lời, không chỉ mô tả:** Dataset có sai khác đáng kể giữa lớp ít và lớp nhiều không? Có bias do độ dài/nhiễu/nguồn không? Những khác biệt ấy có tạo nguy cơ đo F1 sai hoặc shortcut không?

**Ví dụ cách viết đúng:** "Sau khi kiểm tra, nhóm nhận thấy [FACT] ở [N] mẫu ([P]%), do đó [DATA_DECISION]. Điều này ảnh hưởng đến [E2/E4] vì [MECHANISM]."  
**Ví dụ cách viết yếu:** "Chúng tôi dùng Pandas kiểm tra dữ liệu và nhận thấy dữ liệu khá tốt."

## 6.2. Baseline performance (E0–E1)

| Model | Input | Valid Macro-F1 | Test Macro-F1 (final only) | Worst-Class Recall | Training cost | Notes |
|---|---|---:|---:|---:|---:|---|
| Dummy majority | [TO_FILL] | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | Class prior baseline |
| TF-IDF char + LinearSVC | [TO_FILL] | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | Main baseline |

**Phân tích yêu cầu:**

1. Mức cải thiện so với majority-class có ý nghĩa thực tế không?
2. Train–validation gap có cho thấy overfitting không?
3. Hai hoặc ba nhãn nào khó nhất theo F1 và support? Có thể do giao nhau giữa chuyên mục hay do dữ liệu/biểu diễn?
4. Các top-weight n-grams là từ chỉ nội dung, tên chuyên mục hay mẫu ngôn ngữ chung? Chỉ xếp **candidate**, không tuyên bố shortcut.

Hình bắt buộc: normalized confusion matrix và per-class F1/support, mỗi biểu đồ có `Figure X` caption giải thích insight chứ không chỉ nêu tên biểu đồ.

## 6.3. Field ablation results (E2)

| Input | Validation Macro-F1 | Median/mean char length | Incremental value | Per-class changes |
|---|---:|---:|---|---|
| Title only | `[RESULT_PENDING]` | `[RESULT_PENDING]` | Baseline field | `[RESULT_PENDING]` |
| Body only | `[RESULT_PENDING]` | `[RESULT_PENDING]` | So với title | `[RESULT_PENDING]` |
| Title + Body | `[RESULT_PENDING]` | `[RESULT_PENDING]` | So với best single field | `[RESULT_PENDING]` |

**Cách suy luận:** Nếu concat cải thiện Macro-F1 nhưng làm giảm F1 ở `movie-enter`, đọc các ví dụ cụ thể và quan sát feature. Nếu hiệu năng ngang nhau, cân nhắc chi phí xử lý body dài; không tự động cho rằng title 'đầy đủ nội dung hơn'. Nếu title only vượt body, thảo luận tính ngắn gọn và mức cô đọng thông tin tiêu đề, nhưng phải xem nguy cơ tiêu đề chứa tên kênh hoặc các từ template.

**Giới hạn:** So sánh trên validation để chọn cấu hình. Chỉ báo cáo test final cho những cấu hình đã chốt và có kế hoạch từ đầu; không đánh giá thử nhiều lần trên test để tìm mô hình thắng.

## 6.4. Tokenization/feature engineering results (E3)

| Representation | Mode/range | Validation Macro-F1 | WCR | Vocabulary size | Train time | Nhận xét nội dung |
|---|---|---:|---:|---:|---:|---|
| Character TF-IDF | n=(2,4) | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | [TO_FILL] |
| Sudachi word TF-IDF | A | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | [TO_FILL] |
| Sudachi word TF-IDF | B | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | [TO_FILL] |
| Sudachi word TF-IDF | C | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | [TO_FILL] |

**Phân tích bắt buộc:** Có ví dụ từ ghép tiếng Nhật bị tách khác nhau; những từ này có tác động vào lỗi cụ thể hay không? Hiệu năng thay đổi có vượt độ bất định qua folds/seeds? Bộ từ vựng nhỏ hơn có giúp giảm thời gian/chi phí? Một cách biểu diễn đứng đầu trên Macro-F1 có đồng thời đứng đầu về robustness không?

**Feature candidate audit table:**

| Feature | Source field | Category association | Semantic/Editorial/Uncertain | Human justification | Eligible count |
|---|---|---:|---|---|---:|
| `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` |

Chỉ những feature được xác minh là editorial, không thiết yếu và che dấu an toàn mới đi vào E4.

## 6.5. Stress-test results (E4)

| Evaluated model | Clean F1 | Stress F1 | PRG | Eligible N | Eligible EFR | Eligible C2W | Eligible W2C | Net Harm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original model | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` |

**Câu hỏi phân tích:**

1. Những sample nào thực sự bị thay đổi? Tỷ lệ eligible trên toàn test là bao nhiêu?
2. Trên subset eligible, bao nhiêu bài đã đổi nhãn dự đoán?
3. Có bao nhiêu thay đổi gây sai, bao nhiêu sửa đúng? Net harm của phép biến đổi là gì?
4. Những lớp nào nhạy nhất, có đủ support để kết luận không?
5. Có hiệu ứng tương đương trong placebo control không? Nếu có, có thể sự giảm là tác động của xóa văn bản nói chung chứ chưa chắc đặc trưng marker.
6. Feature bị che dấu thực sự không thiết yếu? Đưa ví dụ và bằng chứng người đánh giá.

**Không bao giờ kết luận:** "F1 giảm 15% nghĩa là mô hình học 15% shortcut." Chênh lệch F1 không phải tỷ lệ đóng góp nhân quả của marker. Cách viết hợp lý: "Macro-F1 giảm 0.15 điểm dưới phép che dấu cụ thể, gợi ý mô hình phụ thuộc đáng kể vào những marker đã được kiểm tra." 

## 6.6. Mitigation results (E5): bảng 2×2 bắt buộc

| Train condition | Test original Macro-F1 | Test masked Macro-F1 | PRG | EFR eligible | WCR original | WCR masked |
|---|---:|---:|---:|---:|---:|---:|
| Original text | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` |
| Masked text | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` | `[RESULT_PENDING]` |

**Supplemental comparison**:

- CleanCost = F_AO − F_BO = `[RESULT_PENDING]`
- SRD = PRG_A − PRG_B = `[RESULT_PENDING]`
- C2W reduction on eligible = C2W_A − C2W_B = `[RESULT_PENDING]`
- 95% paired bootstrap CI for SRD = `[RESULT_PENDING]`
- Additional training/inference time = `[RESULT_PENDING]`

**Quy tắc thảo luận:** Nếu B giảm F1 clean, nói rõ mức giảm và ý nghĩa; nếu PRG giảm nhưng WCR tệ đi ở một lớp nhỏ, không gọi cải thiện nhất quán. Nếu B tốt cả hai test conditions và CI ủng hộ, có thể kết luận mitigation là lựa chọn thực nghiệm tốt hơn **trong phạm vi điều kiện thử nghiệm**.

## 6.7. Error analysis — từ số đến nguyên nhân có khả năng

Tối thiểu 10–20 case studies đa dạng và có chiến lược chọn, gồm:

1. Original đúng, masked sai (C2W).
2. Original sai, masked đúng (W2C).
3. Original sai, masked sai nhưng nhãn dự đoán đổi (wrong→different-wrong).
4. Prediction không đổi dù marker bị xóa.
5. Nhầm lẫn giữa hai chuyên mục tương tự; trường hợp title/body xung đột.
6. Cases confidence cao nhưng sai (chỉ dùng 'confidence' nếu đã calibrated; nếu chưa, gọi 'decision score/margin').

**Mẫu bảng minh chứng:**

| Article ID | True label | Original pred | Masked pred | Marker type | Error code | Nhận định dựa trên văn bản |
|---|---|---|---|---|---|---|
| `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` | `[TO_FILL]` |

Đưa vào report vài câu trích **ngắn và được phép sử dụng**, không đăng lại bài báo dài vì giấy phép. Nếu cần mô tả chi tiết, dùng paraphrase tiếng Việt và ID tham chiếu nội bộ.

## 6.8. Tối thiểu ba insight — ví dụ logic, không phải kết quả

### Insight template #1 — Feature utility ≠ feature reliability

**Giả thuyết:** Các marker chức năng biên tập có thể nằm trong top feature và ảnh hưởng dự đoán.

- Quan sát cần có: một/nhóm marker đủ điều kiện được xác minh, tần suất theo class, top coefficients, EFR/C2W sau mask.
- Kết luận nếu có bằng chứng: "Một số tín hiệu có ích cho nhãn nguồn phát hành nhưng gây phụ thuộc vào định dạng văn bản; do đó giá trị predictive không đồng nhất với độ bền vững ngoài những định dạng ấy."
- Hướng khác nếu không có bằng chứng: "Mô hình ít phụ thuộc vào các marker được khảo sát; các token mang nghĩa nội dung chiếm vai trò lớn hơn trong tập thử; không thể khẳng định mọi shortcut đều vắng mặt."

### Insight template #2 — Incremental data ≠ incremental information

**Giả thuyết:** Title/body có giá trị khác nhau theo class và độ dài, concat không nhất thiết luôn tốt hơn.

- Quan sát: bảng E2 + per-class F1 + ví dụ từ đúng sang sai khi thêm field.
- Kết luận nếu có bằng chứng: "Giá trị của thông tin bổ sung phụ thuộc vào sự phù hợp của trường với mục tiêu phân loại; tăng input không bảo đảm tăng chất lượng, nhất là khi đưa thêm thông tin đa chủ đề/biên tập."
- Nếu concat thắng mọi lớp: insight có thể là "việc kết hợp cải thiện đồng đều nhưng chi phí tăng; điều này đặt trade-off hiệu năng vs inference cost", **không cố viết ngược với kết quả**.

### Insight template #3 — Reliability–performance trade-off

**Giả thuyết:** Pipeline masked train giảm PRG và C2W nhưng có thể giảm F1 clean.

- Quan sát: E5 2×2 + SRD + CleanCost + CIs + per-class WCR.
- Kết luận nếu có bằng chứng: "Lựa chọn pipeline phụ thuộc cả chất lượng gốc lẫn tính ổn định trước biến đổi hợp lệ; tối ưu chỉ một metric dẫn đến quyết định không toàn diện."
- Nếu B không cải thiện: "Trong điều kiện marker và phép xử lý được thử, mitigation không mang lợi ích đủ rõ; phức tạp hóa preprocessing chưa có cơ sở."

### Hai insight dự phòng có giá trị (nếu xuất hiện thật)

**Insight 4 — Dataset label provenance shapes the apparent difficulty:** Hai lớp có nội dung giao nhau nên confusion có thể phản ánh phân biệt 'kênh xuất bản', không phải chất lượng hiểu nội dung. Cần ví dụ thực tế và không coi label noise chắc chắn.  
**Insight 5 — Duplicate-aware evaluation changes the result:** Random split có thể cho điểm cao hơn group-aware split vì bài gần trùng bị rải sang hai tập; chỉ đưa ra kết luận nếu chạy ablation split có kiểm soát và không chọn split tùy theo test score.

**Mẫu cách viết 1 insight hoàn chỉnh (điền sau khi có số):**

> "**Observation:** [FEATURE/CONDITION] appeared in [N] of [M] documents, concentrated in [CLASS]. **Experiment:** On a paired set of [N_ELIGIBLE] documents, masking the verified editorial marker changed the predicted label for [EFR]% and increased errors by [NHR] percentage points. **Interpretation:** This pattern is consistent with dependence on a source-specific textual cue, not sufficient to establish general causal reasoning. **Implication:** [PRACTICAL_RECOMMENDATION], subject to [LIMITATION]."

## 6.9. Discuss trade-offs và kiểm tra độ tin cậy

Ngoài điểm trung bình, report phải có:

- Class-level cost: có lớp nào tụt recall mạnh khi tăng robustness chung không?
- Data coverage: số bài có marker, số bài không có marker; kết luận áp dụng cho ai?
- Validity: một số marker có thể mang ý nghĩa hoặc nêu nguồn tin cần thiết? Nếu vậy loại trừ case.
- Compute cost: Sudachi và embeddings tốn thêm bao lâu/memory? Có đáng để giảm PRG chút ít không?
- Uncertainty: paired CIs, số seed; kết quả có nhất quán không?
- Distribution shift: phép xóa marker là **synthetic/controlled stress**, không phải dữ liệu báo chí mới. Không suy rộng.

## 6.10. Cấu trúc Figures/Tables đề xuất cho Chapter 6

| ID | Tên bảng/hình | Minh chứng cho RQ |
|---|---|---|
| Table 6.1 | Data quality summary | Điều kiện nền |
| Table 6.2 | Baseline results with class breakdown | RQ1/RQ2 |
| Figure 6.1 | Class-wise confusion heatmap | RQ1/RQ2 |
| Table 6.3 | Title/body ablation | RQ2 |
| Figure 6.2 | Feature association with verified annotation | RQ1 |
| Table 6.4 | Tokenization/representation comparison | RQ2 |
| Figure 6.3 | Eligible prediction transition matrix before/after masking | RQ3 |
| Table 6.5 | Robustness metrics with C2W/W2C/NHR | RQ3 |
| Figure 6.4 | Paired bootstrap distribution/CI of SRD | RQ4 |
| Table 6.6 | 2×2 mitigation comparison and CleanCost | RQ4 |
| Table 6.7 | Error taxonomy with representative article IDs | RQ1–RQ4 |

Tất cả chart phải có **caption trả lời 'biểu đồ cho thấy điều gì?'**; không có số thì để placeholder `[INSERT_FIGURE_AFTER_EXPERIMENT]`.

---

# CHƯƠNG 7. CONCLUSIONS, LIMITATIONS & FUTURE WORK

## 7.1. Cách kết luận theo RQ, tránh nói chung chung

**RQ1 — Feature associations:** `Trong [N] tài liệu, nhóm nhận diện [N_FEATURES] feature ứng viên; [N_VERIFIED] marker thỏa tiêu chí editorial/non-semantic; các feature mạnh khác biểu hiện [CONTENT/UNCERTAIN].` Trình bày ngắn một bằng chứng định tính và một định lượng.

**RQ2 — Text selection & representation:** `Trong các cấu hình ..., phương án ... có [METRIC] trên validation/final test; độ khác biệt theo class ... ; lời giải thích gắn với các mẫu ...`. Không chỉ ghi 'BERT tốt hơn SVM'.

**RQ3 — Stress sensitivity:** `Trên [ELIGIBLE_N] bài thực sự bị biến đổi, EFR là ..., C2W là ..., W2C là ...; PRG là ... điểm Macro-F1. Mức nhạy cảm tập trung ở ...`. Nếu đủ CI, đưa kết quả định lượng kèm CI.

**RQ4 — Mitigation & trade-off:** `Biện pháp ... thay đổi clean Macro-F1 ... và robustness gap ...; decision criteria được đáp ứng/không đáp ứng; do đó khuyến nghị ... trong phạm vi ...`.

## 7.2. Ba insight cuối phải có structure

Mỗi insight có **Observation → Evidence → Explanation → Actionable implication → Limitation**. Không viết "sử dụng BERT tốt hơn" là insight nếu không giải thích *tại sao* và *trong điều kiện nào*.

## 7.3. Hạn chế tối thiểu phải báo cáo

1. **Label semantics:** Published category không đồng nghĩa chủ đề độc lập được gán nhãn bởi chuyên gia; một bài có thể phù hợp hơn một chuyên mục.
2. **Historical corpus:** Tập dữ liệu phát hành được tổng hợp quanh năm 2012, không chứng minh tính đại diện cho năm 2026.
3. **Kaggle subset:** Phiên bản Kaggle có thể chỉ chứa subset và schema khác corpus gốc; chỉ nghiên cứu đúng phiên bản mà nhóm đã xác minh.
4. **Mask validity:** Không chắc 100% mọi thay đổi đều giữ nguyên nội dung; cần audit và báo mẫu bị loại.
5. **Observational nature:** Feature weights, correlations và perturbation không đủ xác nhận mọi quan hệ nhân quả/học hiểu của mô hình.
6. **Small-group uncertainty:** Eligible subset có thể nhỏ và không phân bố đều giữa các kênh.
7. **Compute scope:** ML cổ điển giúp giải thích, nhưng không đại diện cho mọi kiến trúc Transformer hay ứng dụng quy mô lớn.
8. **Licensing:** Công bố lại bài báo và bản biến đổi cần tuân thủ license gốc; ưu tiên công bố mã và aggregate results.

## 7.4. Khuyến nghị thực tiễn

- Với hệ thống phân loại theo chuyên mục xuất bản, metadata và source features có thể hữu ích nhưng phải định nghĩa minh bạch để tránh nhầm lẫn giữa **channel routing** và **semantic topic classification**.
- Nếu muốn khái quát sang nhiều nguồn, nên kiểm thử nguồn mới/định dạng mới; masking nội bộ không đủ.
- Không áp dụng preprocessing 'xóa hết tên riêng/katakana' theo cảm tính vì có thể xóa thông tin thật.
- Chọn representation không chỉ theo Macro-F1 mà theo chi phí, stability và per-class error profile.

## 7.5. Future work có thể kiểm chứng

- Thu thập external test từ nguồn khác với cơ chế nhãn chuẩn hóa, xin phép sử dụng và kiểm tra drift.
- Xây dựng một tập nhỏ có nhãn *semantic topics* do nhiều người độc lập gán, so sánh với nhãn nguồn xuất bản.
- Kiểm thử *selective classification* (human-in-the-loop) với risk–coverage/AURC và calibrated probabilities.
- Thử frozen contextual embeddings và fine-tuning nếu có bằng chứng rằng tuyến tính không thể biểu diễn các dạng lỗi quan trọng.
- Xem xét thêm phương pháp artifact removal và đo chi phí/hiệu năng trên nhóm nhỏ để tránh đánh đổi không kiểm soát.

## 7.6. Kết luận mẫu an toàn (chỉ dùng sau khi điền số)

> "This study examined [DATASET_VERSION, N, K] Japanese news articles to investigate whether category classification performance depends on source-specific textual cues. Through dataset auditing, controlled input and tokenization ablations, and paired marker-removal tests, we observed [FACT_1], [FACT_2], and [FACT_3]. The targeted preprocessing [did/did not] improve robustness under the specified perturbation, with a clean performance trade-off of [RESULT]. These findings are restricted to the observed published-category labels and the verified transformation procedure; they should not be interpreted as evidence of general semantic understanding or cross-source generalization."

---
# PHỤ LỤC A. KẾ HOẠCH LẬP TRÌNH JUPYTER NOTEBOOK

## A.1. Cấu trúc dự án đề xuất

```text
japanese-news-robustness/
├── README.md
├── requirements.txt
├── configs/
│   ├── experiments.yaml
│   ├── categories.json
│   └── marker_rules.json               # khóa sau audit train/validation
├── data/
│   ├── raw/                           # KHÔNG commit dữ liệu có license hạn chế
│   ├── interim/                       # raw parsed; giữ riêng từ nguồn
│   └── processed/                     # train/val/test ids, masked variants
├── notebooks/
│   └── livedoor_research.ipynb        # notebook trình bày đầy đủ cuối cùng
├── src/
│   ├── data_loader.py
│   ├── audit.py
│   ├── tokenize.py
│   ├── split.py
│   ├── models.py
│   ├── perturb.py
│   ├── metrics.py
│   └── plotting.py
├── outputs/
│   ├── tables/
│   ├── figures/
│   ├── models/
│   ├── predictions/
│   └── logs/
├── reports/
│   ├── final_report.md
│   └── references.bib
└── dataset_manifest.json
```

**Một notebook là sản phẩm nộp, các file `src/` là tùy chọn để code gọn.** Nếu thầy chỉ nhận `.ipynb`, notebook phải có khả năng chạy lại và không phụ thuộc đường dẫn máy người viết. Dữ liệu lấy từ Kaggle qua input path hoặc script tải hợp lệ với quyền truy cập.

## A.2. Cell-by-cell notebook mapping

| Cell block | Nội dung | Output bắt buộc |
|---|---|---|
| 00 | Project overview; RQ; câu hỏi khoa học | Markdown đúng tên đề tài |
| 01 | Environment, Python/library versions, seeds | `environment.json` |
| 02 | Dataset acquisition and source/hash | `dataset_manifest.json` |
| 03 | Raw schema inspection and parser | `df.info`, schema table |
| 04 | Data dictionary, missingness & duplicated articles | `data_quality_summary.csv` |
| 05 | EDA theo category, text length, script ratios | Figures 3.1–3.5 |
| 06 | Candidate editorial patterns (train only) | `marker_audit.csv` |
| 07 | Group-aware split; assert no leakage | `split_manifest.csv` |
| 08 | Dummy + main char TF-IDF baseline | E0–E1 results |
| 09 | Title/body/concat ablation | E2 results |
| 10 | Sudachi A/B/C representation ablation | E3 results |
| 11 | Qualitative feature and marker review | Marker approval table |
| 12 | Paired stress test | E4 paired predictions and metric table |
| 13 | Targeted mitigation (2×2) | E5 matrix, PRG, SRD, CleanCost |
| 14 | Paired bootstrap, per-class and error analysis | CI plots, transition matrix |
| 15 | 3 insights + RQ answers + limitations | Evidence-backed Markdown |
| 16 | Optional calibrated/risk–coverage analysis | Optional figures if implemented |
| 17 | Final reproducibility checks and manifest | Checklist pass/fail |

## A.3. Data loading: gợi ý không phụ thuộc vào schema chưa kiểm chứng

1. Tải bộ Kaggle từ trang chính: `https://www.kaggle.com/datasets/vochicong/livedoor-news`. Nếu dùng Kaggle CLI, xác thực theo hướng dẫn Kaggle và chạy `kaggle datasets download -d vochicong/livedoor-news -p data/raw --unzip`. **Đây là câu lệnh tải dự kiến; cần kiểm tra quyền truy cập và file thực tế.**
2. `print(sorted(Path('data/raw').rglob('*')))` để xem tất cả tên file; không giả định có `news.csv`.
3. Kiểm tra vài bản ghi của mỗi file, cột và encoding. Nếu file là các `.txt`, parse theo định dạng phát hành gốc và xác minh dòng trống sau title.
4. Chuẩn hóa thành DataFrame 5 cột tối thiểu (`article_id`, `category`, `title_raw`, `body_raw`, `source_file`), thêm URL/date nếu có.
5. Lưu dữ liệu interim cho chạy nội bộ; file này không nên đưa vào GitHub nếu license không cho phép.
6. Lưu mapping và counts. Mọi thí nghiệm phải đọc từ một source đã xác minh, không tự tạo missing labels.

## A.4. Code assertions và các lỗi thường gặp

```python
# Pseudocode/checks: cần kết nối với loader và group splitter thực tế.
assert df["article_id"].notna().all()
assert df["category"].notna().all()
assert df["title_raw"].map(type).eq(str).all()
assert df["body_raw"].map(type).eq(str).all()

# Metadata and target must never enter the baseline text feature.
model_input_fields = ["title_norm", "body_norm"]
assert "category" not in model_input_fields
assert "url" not in model_input_fields
assert "source_file" not in model_input_fields

# Group overlap must be empty once data has been split.
assert set(train["near_duplicate_group"]).isdisjoint(
    set(test["near_duplicate_group"]))

# Paired evaluation must preserve order and labels.
assert orig_test["article_id"].tolist() == stress_test["article_id"].tolist()
assert orig_test["category"].tolist() == stress_test["category"].tolist()
```

**Các lỗi cấm:** TF-IDF fit trên toàn dữ liệu rồi split; chọn marker dựa vào nhãn test; xóa URL khỏi raw source mà mất khả năng đối chiếu; gọi margin của SVM là probability; so sánh kết quả 4 class với 9 class; báo score sau khi sửa mô hình theo test nhiều lần.

## A.5. Bảng kết quả máy phải tự xuất

`experiment_results.csv` nên có ít nhất:

```text
run_id, dataset_hash, split_id, seed, experiment_id,
input_fields, text_normalization, tokenizer_name, tokenizer_mode,
vectorizer, ngram_range, min_df, max_df,
classifier, classifier_params,
train_n, val_n, test_n, eligible_n,
macro_f1_clean, macro_f1_stress, robustness_gap,
eligible_flip_rate, c2w, w2c, net_harm,
worst_class_recall_clean, worst_class_recall_stress,
fit_seconds, inference_seconds, notes
```

Không để giá trị trống bị tự gán 0. Những experiment không áp dụng stress phải lưu `NaN`/`not_applicable`; các metric stress trên eligible=0 là `undefined`, không phải 0.

`predictions.csv` chỉ cần `article_id`, `split`, `true_label`, `pred_clean`, `pred_stress`, `eligible`, `is_correct_clean`, `is_correct_stress`, `marker_type`, `removed_char_count` và điểm quyết định nếu hợp lệ. **Không cần đưa nguyên văn body ra file công khai.**

## A.6. Minimum viable project vs full project

**Minimum viable — phải có:** dataset audit, group-safe split, title/body ablation, char/word representation comparison, một stress test marker **nếu có marker hợp lệ**, một mitigation đơn giản, Macro-F1 và EFR/C2W/W2C, 3 insights bằng chứng.  
**Full scope — nếu đủ thời gian:** matched placebo control, bootstrap CI, annotation agreement, time-based analysis, calibrated confidence, AURC, frozen BERT.  
**Stretch scope:** fine-tuning BERT; external data; một bộ nhãn ngữ nghĩa mới do người gán.

**Nếu marker hợp lệ không tồn tại:** Minimum viable chuyển sang đánh giá text-field sensitivity, source-label ambiguity và duplicate-aware robustness. Phải sửa RQ3–RQ4 công khai và đăng ký lại nếu cần; không cố tạo stress 'giữ nguyên nghĩa' không thể xác thực.

---

# PHỤ LỤC B. WORK PACKAGE, REVIEW GATES & CHECKLIST CHO NHÓM

## B.1. Phân việc theo workstream (không phụ thuộc số thành viên)

| Workstream | Sản phẩm | Kiểm tra chất lượng |
|---|---|---|
| Data owner | Source manifest, loader, data dictionary | Có thể truy vết từ raw đến processed |
| EDA lead | Audit tables, charts, hypothesis candidates | Không coi correlation là nguyên nhân |
| Modeling lead | Reproducible baseline + ablation | Fit trên train, val chọn config, test giữ nguyên |
| Robustness lead | Marker audit, transform tests, 2×2 table | Mask semantic-valid, paired IDs và labels |
| Report/review lead | Literature, RQ mapping, metrics, insights | Mọi claim có chứng cứ; không bịa số |

Một người có thể phụ trách nhiều workstream nhưng nên có người khác kiểm tra kết quả độc lập trước khi nộp.

## B.2. Bốn review gates

**GATE 1 — Dataset locked:** Rõ filename, số bài/lớp, 5 cột chính (hoặc mapping tương ứng), checksum, license, source distinctions. Nếu không đạt, không chuyển sang E1.

**GATE 2 — Protocol locked:** RQs, metric definitions, split IDs, seed, marker approval rule và kế hoạch experiment đã được nhóm thống nhất. Nếu không đạt, không so sánh model.

**GATE 3 — Evidence collected:** Có log đầy đủ E0–E5 (hoặc lý do chính thức bỏ E4/E5), bảng paired stress, CI/kết quả support, error cases. Nếu không đạt, không viết claims mạnh.

**GATE 4 — Report defensible:** Mỗi RQ có câu trả lời và bằng chứng, 3 insight không hiển nhiên, không nhầm dataset original/Kaggle, mọi chart tự chạy được, license và limitations có nêu.

## B.3. Những câu thầy có thể hỏi và cách chuẩn bị chứng cứ

| Câu hỏi | Nhóm phải mở được |
|---|---|
| "Mục tiêu quan trọng nhất là gì?" | Problem statement + RQ1–RQ4 + một metric robustness |
| "Dataset có bao nhiêu cột, kiểu gì?" | `df.info`, data dictionary, 5 raw examples, `dataset_manifest.json` |
| "Sao chọn title/body?" | Bảng E2 và rationale input fields |
| "Sao không lấy URL làm input?" | URL có thể gắn trực tiếp với channel → target leakage |
| "Tại sao macro-F1?" | Imbalance/class F1; định nghĩa precision–recall trade-off |
| "Cái gì là shortcut?" | Marker review + perturbation + đối chứng, không chỉ coef |
| "Điểm giảm do xóa text hay do mất marker?" | Audit semantics + placebo, eligible analysis, paired transition |
| "Xóa marker mà accuracy cao hơn có nghĩa gì?" | W2C/C2W breakdown và giới hạn của masking |
| "Có 3 insight nào?" | Mỗi insight có một bảng/hình và ví dụ lỗi tương ứng |
| "Hệ thống có áp dụng dữ liệu mới không?" | Chỉ kết luận trên corpus/synthetic stress; future external test |

---

# PHỤ LỤC C. MASTER PROMPT ĐỂ AI VIẾT BÁO CÁO HỌC THUẬT TỪ TÀI LIỆU NÀY

> **Cách dùng:** Đưa cho AI file Markdown này **và** các dữ liệu/kết quả thực tế (`dataset_manifest.json`, `experiment_results.csv`, figures, error audit). Có thể gửi thêm `.ipynb`. Sau đó dùng prompt dưới đây. Nếu chỉ đưa file blueprint mà chưa có results, yêu cầu AI viết **Chapter 1–4 theo dạng proposal và placeholder Chapter 5–7**, không bịa dữ liệu để lấp bảng.

```text
ROLE:
You are a rigorous academic research writer and reviewer specializing in
Japanese NLP, dataset bias, machine learning evaluation, and reproducible
experimental methodology.

INPUT MATERIALS:
1) Japanese_NLP_Livedoor_Research_Blueprint.md (the governing research specification).
2) Dataset manifest, verified data dictionary, and dataset audit outputs.
3) Jupyter notebook, actual experiment logs, per-class metrics, result CSVs.
4) Error-case annotations and source literature.

GOAL:
Write a professional, coherent research report titled:
"Investigating Spurious Textual Features and Their Impact on Japanese News
Category Classification".

NON-NEGOTIABLE RULES:
- The main scientific question is model dependence on potentially spurious
  source/editorial cues, NOT a model leaderboard.
- Keep target = published news category. Do not call it ground-truth semantic
  topic classification unless externally annotated.
- Do not invent dataset columns, sample counts, class counts, observations,
  statistics, experiments, confidence intervals, human annotations or citations.
- Distinguish verified source facts, observed dataset facts, hypotheses,
  methods, and measured results.
- Never turn hypothetical examples in the blueprint into measured results.
- When data are missing, write [RESULT_PENDING] or [SOURCE_TO_VERIFY] and
  explain exactly what evidence is required.
- Maintain the same train/val/test split; describe prevention of leakage.
- State metric denominators and eligibility conditions precisely.
- Macro-F1 is the main predictive metric; paired Robustness Gap and eligible
  C2W/W2C/Flip Rate are research diagnostics. Do not claim the custom
  diagnostics are standardized community benchmarks.
- For any claim about shortcut reliance, specify marker semantics,
  source/position, paired experimental evidence, controls and limitations.
- Do not claim general cross-source robustness from a single synthetic
  marker-removal test.
- Place citations next to the claims they support, using only real sources
  supplied or independently verified. No citation dumping.
- Write concise academic prose, avoid filler, hype, rhetorical metaphors,
  arbitrary bolding, unnecessary quotes, excessive hyphenation or em-dashes.
- Use consistent technical terminology and explain it at its first mention.
- Introduce equations mainly in Methods/Evaluation, not in Introduction.
- Tables and figures must be numbered, captioned and referenced in prose.
  When a figure is absent, insert [FIGURE X - TO GENERATE FROM ...] rather than
  fabricating a visualization.
- Discuss failed experiments and negative findings as seriously as successful
  experiments. Analyze why metrics move, not merely whether they increase.
- Use a chosen citation standard consistently: [APA 7 or IEEE -- select one].
- Language of final report: [English/Vietnamese -- select one].

REQUIRED CHAPTERS:
1. Introduction: background, problem statement, scope, objectives, RQs,
   hypotheses, contribution and limitations.
2. Literature Review: Japanese segmentation; char/word/contextual features;
   dataset artifacts and shortcut learning; behavioral tests; related work;
   well-defined research gap.
3. Dataset Understanding: provenance, Kaggle-vs-original distinction,
   verified schema, each column's type and use, target semantics, EDA,
   duplicates/missing/encoding/boilerplate, ethical/license issues.
4. Methodology: full workflow, leak-safe split, baseline, E0-E5, intervention
   validity rules, metrics and formulas, paired evaluation, uncertainty,
   2x2 mitigation and trade-off protocol.
5. Evaluation Framework (if kept as a separate chapter): Macro-F1 and
   alternatives; Robustness Gap; EFR; C2W; W2C; Net Harm; WCR; SRD;
   conditional and absolute metrics; optional Brier/ECE/AURC only when valid.
6. Results and Discussion: actual data tables, visualizations, errors,
   RQ-wise interpretation, 3 evidence-based non-obvious insights and limits.
7. Conclusion and Future Work: concise answers to RQs, decision trade-offs,
   limitations and follow-up studies.

DELIVERY FORMAT:
- Produce complete report prose with numbered section/subsection headings.
- Provide every table caption and evidence anchor (source file / result CSV).
- At the end, include a "Claim–Evidence Audit" table with columns:
  Claim | Evidence file/figure | Source/experiment | Verification status.
- At the end, provide an "Unresolved Items" list; do not silently fix gaps.
- Do not add new experiments or change primary metrics without explicit notice.

FIRST RESPONSE:
Before drafting, summarize what real evidence exists and what is still
missing. Then draft only what the evidence supports; leave unmistakable
placeholders for missing results.
```

### C.1. Prompt ngắn cho chương Methods (nếu cần phát triển code từ file này)

```text
Based strictly on the attached research blueprint and verified dataset schema,
implement the E0-E5 experiments in a reproducible notebook. Begin with data
integrity tests, leakage-free group-aware splitting and a char TF-IDF+LinearSVC
baseline. Change one variable at a time; never inspect test labels to choose
editorial markers. Output a dataset manifest, all experiment CSVs, paired
predictions, per-class metrics, bootstrap CIs and figures. Do not fabricate
results, do not create spurious data to make a hypothesis true, and log every
failed experiment with a diagnosis. Show all assumptions as explicit checks.
```

### C.2. Prompt ngắn để audit chất lượng báo cáo sau khi hoàn thành

```text
Audit this research report against the blueprint. For each Research Question,
identify the exact figure/table and dataset evidence supporting the conclusion.
Flag all unverified assertions about the Kaggle version, incorrect formulas,
metadata leakage, unfair model comparisons, metric-shopping, invalid label-
invariance claims, overstatements about Japanese semantic understanding,
and unsupported causal claims. Return a prioritized correction list and
cite the precise section/line requiring change.
```

---

# PHỤ LỤC D. NGUỒN THAM KHẢO ĐÃ KIỂM CHỨNG VÀ NGUỒN CẦN KIỂM TRA KHI TRIỂN KHAI

**Chú ý:** Các URL dưới đây là nguồn được tìm và đối chiếu trong quá trình lập blueprint; số trang/DOI nên được lấy từ bản công bố cuối khi soạn References. Không đưa các tài liệu này vào report nếu không thực sự sử dụng chúng để hỗ trợ một nhận định.

1. **RONDHUIT Co., Ltd.** *Livedoor News Corpus — official download and licensing*. Trang phát hành chính thức (English): https://www.rondhuit.com/download_en.html ; Japanese: https://www.rondhuit.com/download.html . **[S]** Xác nhận 9 kênh, thời điểm thu thập đầu tháng 9/2012, đã cố loại HTML và giấy phép theo từng bài. Không trực tiếp xác nhận nội dung bản Kaggle.
2. **Takaoka, K., Hisamoto, S., Kawahara, N., Sakamoto, M., Uchida, Y., & Matsumoto, Y. (2018).** *Sudachi: a Japanese Tokenizer for Business*. LREC 2018. https://aclanthology.org/L18-1355/ . **[S]** Cơ sở về chia từ đa độ chi tiết, chuẩn hóa và hạn chế tokenization tiếng Nhật.
3. **Geirhos, R., et al. (2020).** *Shortcut learning in deep neural networks*. Nature Machine Intelligence, 2, 665–673. DOI: https://doi.org/10.1038/s42256-020-00257-z . **[S]** Nền tảng khái niệm shortcut learning nói chung.
4. **Ribeiro, M. T., Wu, T., Guestrin, C., & Singh, S. (2020).** *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList*. ACL 2020, 4902–4912. DOI: https://doi.org/10.18653/v1/2020.acl-main.442 ; https://aclanthology.org/2020.acl-main.442/ . **[S]** Behavioral tests, invariance under semantics-preserving transformations.
5. **Kikuta, N., & Shinnou, H. (2021).** *Application of Mix-Up Method in Document Classification Task Using BERT*. RANLP 2021, 679–683. https://aclanthology.org/2021.ranlp-1.77/ . **[S]** Liên quan trực tiếp Livedoor, lựa chọn tài liệu trộn và accuracy; không phải bằng chứng có shortcut trong bản dữ liệu nhóm đang dùng.
6. **Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018).** *The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing*. ACL 2018. https://aclanthology.org/P18-1128/ . **[S]** Lập luận về significance/paired testing trong NLP.
7. **scikit-learn developers.** *Model evaluation: quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html ; *f1_score*: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html ; *balanced_accuracy_score*: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html ; *brier_score_loss*: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html ; *calibration*: https://scikit-learn.org/stable/modules/calibration.html . **[S]** Định nghĩa metric, limitations, probability calibration; ghi phiên bản cài trong experiment.
8. **Geifman, Y., & El-Yaniv, R. (2017).** *Selective Classification for Deep Neural Networks*. NeurIPS 2017. https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html . **[S]** Cơ sở trade-off risk/coverage nếu muốn mô hình có lựa chọn từ chối dự đoán.
9. **Nagisa documentation.** *Tutorial (Japanese Text Classification)*. https://nagisa.readthedocs.io/en/develop/tutorial_text_classification.html . **[S]** Ví dụ công khai Livedoor full corpus **7.367 bài / 9 category**; đây là tutorial, không phải kết quả thí nghiệm của nhóm.
10. **shunk031/Hugging Face community loader.** *livedoor-news-corpus.py*, https://huggingface.co/datasets/shunk031/livedoor-news-corpus/blob/main/livedoor-news-corpus.py ; dataset card https://huggingface.co/datasets/shunk031/livedoor-news-corpus . **[S]** Loader thể hiện `url`, `date`, `title`, `content`, `category`; parse 3 dòng đầu làm metadata/title, thư mục làm category. **Không** là bằng chứng schema Kaggle.
11. **University of Brasília thesis — source referenced Kaggle variant**: https://repositorio.unb.br/jspui/bitstream/10482/49811/1/LiriamMichiEnamoto_TESE.pdf . **[S, limited]** Một nghiên cứu có ghi dữ liệu Livedoor lấy từ `https://www.kaggle.com/datasets/vochicong/livedoor-news`, sử dụng 4.572 văn bản và 4 lớp; có thể đã lọc subset. **Không** chứng minh bản Kaggle hiện nay có chính xác số hàng/cột như vậy.
12. **Kaggle dataset landing page — source to verify with actual download**: https://www.kaggle.com/datasets/vochicong/livedoor-news . **[D]** Link công khai; file inventory/schema/số mẫu phải lấy bằng cách tải và kiểm tra, không được suy từ loader khác.
13. **WorksApplications Sudachi documentation (optional method reference)**: https://github.com/WorksApplications/Sudachi/blob/develop/README.md . **[S]** Ví dụ split modes A/B/C và cách từ ghép thay đổi khi chia đơn vị.
14. **CO3135 course materials uploaded to project**: *Session-05-DataPrep-EN.pdf* (split before preprocessing; train-only fitting; CV; reproducibility), *Session-06-Evaluation-EN.pdf* (macro metrics, confusion matrix, gap, class-wise analyses), *Session-07-ML-FeatureExtraction-EN.pdf* (TF-IDF vs embeddings, frozen feature extraction, baseline). **[Course support]** Dùng để căn chỉnh kỹ năng/thực nghiệm, **không thay thế nghiên cứu học thuật trong References**.

---

# PHỤ LỤC E. FINAL ACCEPTANCE CHECKLIST

## E.1. Dữ liệu

- [ ] Đã tải bản Kaggle thật, ghi phiên bản, filename, checksum, dataset license.
- [ ] Đã xác nhận số mẫu, số class, tất cả column/dtype và mapping target.
- [ ] Đã chứng minh input có tồn tại (`title`, `body`) hoặc giải thích vì sao đổi source.
- [ ] Đã lập EDA theo category, trường văn bản, missing, duplicate, marker candidates.
- [ ] Đã bảo toàn raw data và chỉ dùng metadata cho audit/split.

## E.2. Phương pháp

- [ ] RQ1–RQ4 liên kết trực tiếp với E0–E5.
- [ ] Train/validation/test group-disjoint; preprocessing fit trên train.
- [ ] Primary metric và robust diagnostics đã chốt trước khi xem final test.
- [ ] Có baseline dummy, kiểm soát classifier/split khi so sánh input và tokenizer.
- [ ] Marker được xác minh không thiết yếu, không che semantic content.
- [ ] Stress uses paired IDs, label-invariance kiểm tra và đủ eligible samples.
- [ ] E5 sử dụng đúng ma trận 2×2; report cả điểm gốc và điểm stress.

## E.3. Kết quả và báo cáo

- [ ] Có Macro-F1 và support theo lớp, confusion matrix, WCR.
- [ ] Có EFR, C2W, W2C, NHR trên eligible subset và PRG trên paired full test.
- [ ] Có CI/seed hoặc ghi rõ tại sao chưa có và không khẳng định chênh lệch nhỏ.
- [ ] Có ít nhất 3 insights **quan sát thực tế**: evidence, explanation, implication, limitation.
- [ ] Không có số bịa, không có hình/bảng giả được trình bày như kết quả.
- [ ] Không nhầm nhãn chuyên mục với nhãn chủ đề ngữ nghĩa độc lập.
- [ ] Không suy rộng phép mask thành chứng cứ tổng quát cho dữ liệu báo chí mới.
- [ ] References chính xác từng claim; quyền sử dụng corpus được tôn trọng.
- [ ] Notebook có thể chạy từ đầu đến cuối và lưu đúng log/seed/hash/split.

---

## GHI CHÚ CHỐT CUỐI

**Phần đã chốt:** câu hỏi nghiên cứu, phạm vi nhãn, kiến trúc phương pháp, baseline, nhóm metric chính, điều kiện valid stress test, các chương báo cáo và deliverables.  
**Phần chờ kiểm chứng trước khi làm:** bản Kaggle thực tế có bao nhiêu mẫu/cột/lớp; có `title`/`body` không; marker biên tập không thiết yếu có đủ số lượng không; quy tắc license cụ thể của file tải về.  
**Phần chỉ được viết sau khi chạy:** bảng kết quả, 3 insight cuối cùng, claim về shortcut reliance, claim về hiệu quả mitigation và mọi so sánh có ý nghĩa thống kê.

**Một câu để nhớ khi bảo vệ:** *"We investigate what the classifier relies on, not merely how often it is correct."*
