# Chọn biểu đồ kiểm soát thích ứng với ngân sách rà soát sau mỗi lượt

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

**Kim Phuc Tran · Quality and Reliability Engineering International · Được chấp nhận đăng tháng 12/2026**

Phương pháp chọn một trong các biểu đồ đã qua thẩm định dựa trên phân bố xác suất của các chế độ vận hành. Sau mỗi lượt giám sát, hệ thống có thể yêu cầu phản hồi để cập nhật phân bố này hoặc dành lượt rà soát cho quyết định sau.

## So sánh các chính sách

![Chi phí và ngân sách rà soát](docs/images/replay-dashboard.png)

Sau khi tải kho mã, mở [báo cáo tương tác](docs/replay-dashboard.html) trong trình duyệt và chọn kiểu dữ liệu để so sánh các chính sách. Giao diện chạy không cần máy chủ. Dùng các lệnh sau để tạo báo cáo từ lần mô phỏng mới.

```bash
python quick_replay.py --campaigns 100 --output runs/interface-example
python report_dashboard.py runs/interface-example
```

Ví dụ so sánh chín chính sách trên 100 chiến dịch ghép cặp cho mỗi bài toán trong năm bài toán mô phỏng. Mỗi chiến dịch trong số 500 chiến dịch gồm 24 lượt giám sát và tối đa bốn lượt rà soát. Ví dụ này chưa đủ để kết luận về ưu thế có ý nghĩa thống kê.

## Cài đặt và chạy thử

Môi trường tham chiếu dùng Python 3.12. Sáu gói cơ bản đủ để chạy thử. Nghiên cứu đầy đủ dùng thêm các gói trong `requirements_colab.txt` và cần trình biên dịch C++ cho một số phép tính.

```bash
python -m pip install -r requirements.txt
python code/rl.py
python code/generate_banks.py --self-test
python quick_replay.py --campaigns 20
```

Năm bộ dữ liệu mô phỏng độc lập kèm siêu dữ liệu và mã băm gồm dữ liệu liên tục đơn biến và đa biến, dữ liệu nhị thức và Poisson đơn biến, cùng dữ liệu đa thức đa biến. Chương trình cố định mô hình chọn biểu đồ trước khi đọc dữ liệu đánh giá. Mỗi lần chạy cần một thư mục đầu ra mới trong `runs/`. Chính sách biết trước chế độ ẩn chỉ dùng làm mốc so sánh trong mô phỏng.

## Thí nghiệm đầy đủ

Các bước hiệu chuẩn, chứng nhận, lựa chọn và đánh giá dùng dữ liệu độc lập. Thiết kế chính gồm 40 bài toán, mỗi bài toán có 400 chiến dịch.

```bash
python code/generate_banks.py --workers 2 --resume
python code/run_study.py --prepare --self-test
python code/run_study.py --primary
python code/run_study.py --sensitivities
```

| Tệp | Chức năng |
|---|---|
| `code/charts.py`, `generate_banks.py` | Biểu đồ và bộ dữ liệu |
| `code/rl.py`, `run_study.py` | Lập kế hoạch và mô phỏng chiến dịch |
| `code/decision_explanations.py`, `feedback_adapter.py` | Giải thích quyết định rà soát và xử lý phản hồi |
| `code/revision_*.py` | Vận hành, giai đoạn I và học có giám sát |
| `r2/spc_metrics/`, `r2/case_data/` | Dịch chuyển lâu dài và dữ liệu gia công phay của NASA |

## Dữ liệu và giới hạn

Mỗi phần mở rộng cần dữ liệu đầu vào riêng. Xem quy trình, trợ giúp của từng chương trình và [DATA_ATTRIBUTION.txt](DATA_ATTRIBUTION.txt) để chuẩn bị dữ liệu MetroPT, vòng găng pít-tông và NASA. Kho mã không kèm dữ liệu thô, mô hình đã huấn luyện hay kết quả cũ. Một số báo cáo cần chạy lại nghiên cứu tương ứng.

Khi chuẩn bị kho mã, tác giả đã chạy các bước tự kiểm tra và 12 chiến dịch cho mỗi bài toán trong năm bài toán. Toàn bộ thí nghiệm quy mô lớn và các phần mở rộng chưa được chạy lại.

Python 3.12.16 · NumPy 2.3.5 · SciPy 1.17.0 · pandas 2.2.3 · scikit-learn 1.8.0

## Trích dẫn

Tran, K. P. (in press). Budgeted post-run review for adaptive control-chart selection. *Quality and Reliability Engineering International*.
