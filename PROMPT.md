# Prompt tạo cấu trúc project Deep Learning mới

````text
Hãy tạo bộ khung cho một project nghiên cứu Deep Learning bằng Python/PyTorch theo kiến trúc config-driven.

Thông tin project:

- Tên project: [PROJECT_NAME]
- Bài toán: [TASK_DESCRIPTION]
- Dataset: [DATASET_NAME]
- Phương pháp chính: [METHOD_NAME]
- Loại mô hình: [MODEL_TYPE]
- Các baseline/thí nghiệm dự kiến: [EXPERIMENT_LIST]

Yêu cầu quan trọng:

1. Chỉ xây dựng cấu trúc project, file, config và giao diện giữa các module.
2. Không cần viết thuật toán, công thức loss, xử lý dữ liệu hay nội dung nghiên cứu cụ thể.
3. Không sao chép logic nghiệp vụ từ bất kỳ project tham khảo nào.
4. Trong các file Python, chỉ cần:
   - module docstring;
   - import tối thiểu nếu cần;
   - class/function signature tổng quát;
   - type hint;
   - docstring mô tả trách nhiệm;
   - `raise NotImplementedError` hoặc TODO ở phần chưa triển khai.
5. Project phải dễ mở rộng thí nghiệm, ablation, backbone, dataset và metric mà không phải sửa entry point.
6. Không sinh dataset, checkpoint, model weight, log, cache hoặc kết quả thực nghiệm giả.

Tạo cấu trúc sau:

[PROJECT_NAME]/
├── .gitignore
├── README.md
├── environment.yaml
│
├── checkpoints/
│   └── .gitkeep
│
├── configs/
│   ├── _base_.yaml
│   ├── e0_baseline.yaml
│   ├── e1_[experiment_name].yaml
│   ├── e2_[experiment_name].yaml
│   ├── ...
│   ├── eN_[proposed_method].yaml
│   │
│   ├── ablations/
│   │   ├── [method]_[component_a].yaml
│   │   ├── [method]_[component_b].yaml
│   │   ├── [method]_[hyperparameter_variant].yaml
│   │   └── ...
│   │
│   └── backbones/
│       ├── [method]_[backbone_a].yaml
│       ├── [method]_[backbone_b].yaml
│       └── ...
│
├── datasets/
│   ├── preprocessing_data.py
│   ├── dataset.py
│   └── dataloader.py
│
├── models/
│   ├── backbone.py
│   └── model.py
│
├── options/
│   ├── train_option.py
│   └── eval_option.py
│
├── trainers/
│   └── [method]_trainer.py
│
├── tools/
│   ├── train.py
│   └── eval.py
│
├── utils/
│   ├── loss.py
│   ├── metrics.py
│   └── utils.py
│
└── manuscripts/
    ├── main.tex
    ├── refs.bib
    └── main.pdf

Không thêm `__pycache__`, `.pytest_cache`, dataset thật, checkpoint thật hoặc các file tạm vào source control.

## 1. Quy định cho hệ thống cấu hình

Project phải sử dụng YAML làm nguồn cấu hình chính.

### `configs/_base_.yaml`

Đây là cấu hình nền dùng chung cho mọi thí nghiệm. Tổ chức tối thiểu thành các nhánh:

```yaml
name: base

data:
  root:
  split_dir:
  num_classes:
  input_size:
  split_seed:
  augment:
  loader:

model:
  backbone:
  pretrained:
  dropout:

train:
  epochs:
  seeds:
  device:
  amp:
  deterministic:
  grad_clip:
  log_every:
  eval_every:
  early_stop_patience:
  monitor:
  monitor_mode:
  resume:
  optimizer:
  scheduler:
  rampup:

loss:
  name:
  label_smoothing:
  params:

eval:
  split:
  metrics:
  batch_size:
  final_evaluation:

output:
  root: checkpoints
```

Chỉ tạo schema và giá trị placeholder hợp lý; không ghi cấu hình gắn với nội dung của project tham khảo.

### Kế thừa cấu hình

Các file thí nghiệm phải kế thừa bằng khóa `_base_`:

```yaml
_base_: _base_.yaml
name: e0_baseline
```

Các ablation kế thừa từ cấu hình phương pháp chính:

```yaml
_base_: ../eN_[proposed_method].yaml
name: abl_[variant_name]
```

Các cấu hình backbone cũng kế thừa từ cấu hình phương pháp:

```yaml
_base_: ../eN_[proposed_method].yaml
name: [method]_[backbone]
model:
  backbone: [backbone_name]
```

Hệ thống nạp config phải hỗ trợ:

- kế thừa YAML đệ quy qua `_base_`;
- deep merge dictionary;
- config con ghi đè config cha;
- truy cập cả kiểu dictionary và attribute;
- ghi đè bằng dotted key, ví dụ:
  `--set train.optimizer.lr=0.001 model.backbone=resnet50`;
- lưu resolved config vào thư mục kết quả;
- phát hiện đường dẫn kế thừa vòng lặp;
- báo lỗi rõ ràng khi thiếu trường bắt buộc.

Mỗi thí nghiệm chỉ nên ghi những giá trị khác với `_base_.yaml`.

## 2. Trách nhiệm từng module

### `datasets/preprocessing_data.py`

Định nghĩa giao diện cho:

- đọc metadata hoặc annotation;
- kiểm tra dữ liệu tồn tại;
- xây dựng train/validation/test split;
- stratified split nếu phù hợp;
- lưu và đọc split;
- thống kê số lượng mẫu/lớp;
- CLI để chạy preprocessing độc lập.

Không viết xử lý dành riêng cho dataset cụ thể; sử dụng placeholder và TODO.

### `datasets/dataset.py`

Định nghĩa:

- lớp Dataset kế thừa `torch.utils.data.Dataset`;
- khởi tạo từ config và split;
- `__len__`;
- `__getitem__`;
- tải một sample;
- preprocessing và augmentation;
- trả về dictionary thống nhất, chẳng hạn:
  `image`, `label`, `sample_id` và metadata tùy chọn;
- phương thức lấy label hoặc class prior nếu cần;
- hàm khôi phục normalization phục vụ trực quan hóa.

### `datasets/dataloader.py`

Định nghĩa:

- `build_dataset`;
- `build_dataloader`;
- `build_train_loader`;
- `build_eval_loaders`;
- worker seeding;
- cấu hình batch size, worker, shuffle, drop-last, pin-memory;
- DataLoader đánh giá phải deterministic.

### `models/backbone.py`

Định nghĩa:

- wrapper chung cho backbone;
- factory `create_backbone`;
- hỗ trợ ít nhất một backend chuẩn như torchvision;
- có thể mở rộng sang timm;
- thuộc tính số chiều feature đầu ra;
- `forward_features`;
- global pooling;
- hàm liệt kê hoặc kiểm tra backbone hợp lệ.

Không cần triển khai danh sách backbone cụ thể ngoài placeholder.

### `models/model.py`

Định nghĩa:

- class mô hình chính;
- backbone;
- prediction head;
- `forward`;
- factory `build_model(cfg)`;
- parameter groups cho optimizer nếu cần learning rate khác nhau;
- model summary như số tham số, backbone và kích thước đầu ra;
- hook hoặc method cho feature/attention map nếu bài toán cần.

### `utils/loss.py`

Định nghĩa:

- các loss component tổng quát;
- class criterion chính;
- factory `build_criterion(cfg, ...)`;
- đầu vào và đầu ra loss phải có type hint;
- loss trả về tổng loss và dictionary các thành phần để logging;
- không hard-code tên phương pháp hoặc công thức nghiên cứu.

### `utils/metrics.py`

Định nghĩa:

- metric accumulator;
- cập nhật theo từng batch;
- tổng hợp metric cuối epoch;
- tổng hợp nhiều lần chạy;
- mean và standard deviation;
- sinh bảng Markdown;
- sinh dòng LaTeX nếu cần cho manuscript;
- tách metric khỏi trainer để dễ tái sử dụng.

### `utils/utils.py`

Cung cấp hạ tầng dùng chung:

- `Config`;
- deep merge;
- nạp YAML có `_base_`;
- dotted-key getter/setter;
- CLI override;
- seed toàn cục và worker seed;
- device resolution;
- logger;
- average meter;
- timer;
- checkpoint save/load;
- JSON save/load;
- lưu resolved config;
- đếm tham số;
- format metric;
- đo tài nguyên nếu có.

Không đặt logic dataset, model hoặc thuật toán trong file này.

### `options/train_option.py`

Xây dựng CLI huấn luyện, tối thiểu gồm:

- `--config`;
- `--name`;
- `--seed` và `--seeds`;
- `--epochs`;
- `--batch-size`;
- `--backbone`;
- `--device`;
- `--output-root`;
- `--resume`;
- `--amp` và `--no-amp`;
- `--workers`;
- `--debug`;
- `--set KEY=VALUE`.

Cần có:

- parser builder;
- hàm áp dụng CLI vào config;
- validation cấu hình;
- chế độ debug chạy ít epoch/batch và một seed.

### `options/eval_option.py`

Xây dựng CLI đánh giá, tối thiểu gồm:

- `--config`;
- `--checkpoint`;
- `--split`;
- `--device`;
- `--batch-size`;
- `--workers`;
- `--out`;
- `--aggregate`;
- `--latex`;
- `--set KEY=VALUE`.

Nếu không truyền config, cho phép lấy resolved config đã lưu trong checkpoint.

### `trainers/[method]_trainer.py`

Định nghĩa trainer chịu trách nhiệm:

- khởi tạo dataset, dataloader, model, criterion;
- optimizer và scheduler;
- resume checkpoint;
- train một epoch;
- validation;
- evaluation;
- early stopping;
- chọn best checkpoint theo metric trong config;
- lưu `best.pth` và `last.pth`;
- lưu lịch sử huấn luyện;
- chạy nhiều seed;
- tổng hợp mean ± standard deviation;
- inference-only mode;
- logging chi phí thời gian và tài nguyên.

Không đặt argparse trực tiếp trong trainer.

### `tools/train.py`

Là entry point mỏng:

1. gọi `parse_train_args`;
2. nhận resolved config;
3. gọi `run_experiment(cfg)`.

Không chứa training loop hoặc logic mô hình.

### `tools/eval.py`

Là entry point đánh giá:

- đánh giá một checkpoint;
- tổng hợp nhiều file kết quả;
- xuất JSON;
- in bảng Markdown;
- tùy chọn xuất LaTeX;
- không chứa trực tiếp implementation metric.

## 3. Quy ước output

Kết quả mỗi thí nghiệm phải có cấu trúc:

```text
checkpoints/
└── <experiment_name>/
    ├── seed<seed_1>/
    │   ├── config.yaml
    │   ├── best.pth
    │   ├── last.pth
    │   ├── history.json
    │   ├── evaluation.json
    │   ├── cost.json
    │   └── train.log
    ├── seed<seed_2>/
    │   └── ...
    ├── summary.json
    └── summary.md
```

Checkpoint nên lưu tối thiểu:

- model state;
- optimizer state;
- scheduler state;
- epoch;
- best metric;
- resolved config;
- seed;
- metadata cần để tái lập lần chạy.

Không tạo các file kết quả thật khi scaffold project.

## 4. `README.md`

Tạo README dạng template với các mục:

1. Tên và mô tả project.
2. Mục tiêu nghiên cứu.
3. Cài đặt môi trường.
4. Chuẩn bị dữ liệu.
5. Preprocessing.
6. Cách chạy baseline.
7. Cách chạy phương pháp chính.
8. Cách chạy nhiều seed.
9. Cách ghi đè config.
10. Cách thay backbone.
11. Cách chạy ablation.
12. Đánh giá checkpoint.
13. Tổng hợp kết quả.
14. Cấu trúc project.
15. Quy ước output.
16. Hướng dẫn tái lập thực nghiệm.

Dùng placeholder thay cho kết quả hoặc tuyên bố nghiên cứu chưa có bằng chứng.

## 5. `environment.yaml`

Tạo Conda environment tổng quát gồm:

- tên environment theo project;
- Python;
- pip;
- PyTorch;
- torchvision nếu cần;
- CUDA package ở dạng có thể thay đổi;
- NumPy;
- Pillow;
- PyYAML;
- tqdm;
- matplotlib;
- timm trong nhóm pip nếu project dùng nhiều backbone.

Chỉ khai báo dependency thật sự cần cho skeleton.

## 6. `.gitignore`

Bỏ qua tối thiểu:

```gitignore
__pycache__/
*.py[cod]
*.pth
*.pt
*.log
.pytest_cache/
.ipynb_checkpoints/
datasets/<DATASET_DIRECTORY>/
checkpoints/*
!checkpoints/.gitkeep
```

Có thể bổ sung file IDE, môi trường ảo và artefact LaTeX, nhưng không ignore source, config hoặc manuscript nguồn.

## 7. Manuscript

Tạo:

- `manuscripts/main.tex`: bộ khung bài báo với title, abstract, introduction, related work, method, experiments, results, limitations, conclusion;
- `manuscripts/refs.bib`: file bibliography placeholder;
- `manuscripts/main.pdf`: không cần tạo nếu chưa biên dịch.

Không viết nội dung nghiên cứu, kết quả, citation hoặc số liệu giả.

## 8. Chất lượng scaffold

Đảm bảo:

- import giữa các module nhất quán;
- đường dẫn được xử lý bằng `pathlib.Path`;
- public function có type hint và docstring;
- entry point có `if __name__ == "__main__":`;
- không hard-code đường dẫn máy cá nhân;
- không nhúng cấu hình thí nghiệm vào source code;
- trainer không phụ thuộc vào tên experiment cụ thể;
- thêm thí nghiệm mới chỉ cần thêm YAML;
- thêm backbone mới chủ yếu sửa `models/backbone.py`;
- thêm metric mới chủ yếu sửa `utils/metrics.py`;
- tất cả output đều đi qua `output.root`;
- cấu trúc có thể chạy import/CLI help dù logic nghiệp vụ chưa triển khai.

Cuối cùng, hãy xuất:

1. Cây thư mục hoàn chỉnh.
2. Danh sách trách nhiệm của từng file.
3. Nội dung skeleton tối thiểu của từng file.
4. Các lệnh ví dụ để:
   - tạo môi trường;
   - preprocessing;
   - train;
   - debug;
   - chạy nhiều seed;
   - override config;
   - evaluate;
   - aggregate kết quả.
5. Danh sách TODO cần hoàn thiện khi biết nội dung bài toán thật.
````

## Ghi chú về cấu trúc tham khảo

- Không đưa các file tạm hoặc file chưa được Git theo dõi vào cấu trúc project mới.
- Không đưa `__pycache__`, `.pytest_cache`, model weight, log hoặc dataset thật vào source control.
- `manuscripts/main.pdf` là artefact biên dịch tùy chọn; nguồn chính là `main.tex` và `refs.bib`.
- Thư mục `draft/` chỉ nên được thêm nếu project mới thực sự cần lưu notebook hoặc bản nháp nghiên cứu.
