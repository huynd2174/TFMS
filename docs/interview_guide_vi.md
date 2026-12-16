# TFMS · Từ giá đóng cửa đến kiểm định dự báo

## Giới thiệu trong một phút

Bài toán của TFMS là kiểm tra xem thông tin giá và khối lượng đã biết sau khi đóng cửa có giúp dự báo tỷ suất sinh lời phiên kế tiếp hay không. Năm mã cổ phiếu có 777 phiên chung. Mỗi mã được kiểm tra ở bốn giai đoạn liên tiếp, mỗi giai đoạn 63 phiên. Dự báo mức thay đổi bằng 0 có sai số tuyệt đối trung bình 220,24 điểm cơ bản. Random Forest đạt 227,31 điểm, cao hơn 7,07 điểm. Kết quả này cho thấy cần giữ mô hình đơn giản làm mốc khi thử thêm đặc trưng. Các số liệu chỉ phản ánh sai số dự báo trong mẫu đã kiểm tra.

## Cách kể trong ba phút

1. **Dữ liệu.** Mở bảng coverage. TSLA bắt đầu ngày 13/01/2020, muộn hơn bốn mã còn lại bảy phiên. Bỏ bảy phiên đầu của mỗi mã kia để so sánh cùng khoảng thời gian. Kiểm tra ngày trùng, giá hoặc khối lượng không hợp lệ và ngày thiếu giữa các mã.
2. **Phân tích.** Mở paths.png. TSLA có mức tăng cả kỳ cao nhất nhưng cũng từng giảm 73,6% từ đỉnh trước đó. Mức tăng cuối kỳ không diễn tả hết biến động mà người theo dõi phải trải qua.
3. **Mô hình.** Dùng tỷ suất thay đổi 1, 5, 20 phiên, độ lệch chuẩn 20 phiên và tỷ lệ khối lượng so với trung bình 20 phiên. Huấn luyện lại trước mỗi giai đoạn kiểm tra trên toàn bộ dữ liệu quá khứ đủ điều kiện.
4. **Kết quả.** Mở benchmark.png. Ô âm nghĩa là Random Forest có sai số thấp hơn dự báo 0. Chỉ có 6/20 ô âm. GOOG và MSFT không có ô âm nào. Đề xuất đánh giá trên một giai đoạn mới trước khi kết luận rộng hơn.

## Câu hỏi thường gặp

**1. Dự báo cụ thể là gì?** Sau phiên t, dự báo giá điều chỉnh phiên t+1 chia cho giá điều chỉnh phiên t rồi trừ 1.

**2. Vì sao không dùng cách chia ngẫu nhiên?** Khi trộn ngày, một hàng ở tương lai có thể lọt vào tập huấn luyện cho dự báo ở quá khứ.

**3. Rủi ro của phiên bản ban đầu là gì?** RFR dùng Close cùng ngày để ước lượng Adj Close và chia ngẫu nhiên. LSTM chuẩn hóa toàn bộ chuỗi trước khi chia. Vì mục tiêu đã đổi, không thể so trực tiếp điểm cũ và mới.

**4. Vì sao bỏ một hàng giữa hai tập?** Nhãn của mỗi hàng dùng giá ngày kế tiếp. Bỏ một hàng để ngày cuối cùng dùng tính nhãn huấn luyện sớm hơn ngày đầu tiên tạo dự báo kiểm tra.

**5. Dùng giá trong giai đoạn kiểm tra để tạo đặc trưng có hợp lệ?** Có, nếu giá đã biết tại thời điểm dự báo. Mô hình được giữ cố định suốt 63 phiên, còn đặc trưng cập nhật sau từng phiên.

**6. Vì sao vẫn giữ dự báo 0?** Đó là cách dùng giá hôm nay làm dự báo ngày mai. Nó cho biết mô hình phức tạp có thực sự giảm sai số hay không.

**7. Random Forest hoạt động thế nào?** Mỗi cây phân chia dữ liệu thành các nhóm dựa trên đặc trưng. Mô hình lấy trung bình dự báo của 80 cây. Cấu hình được giữ nguyên cho mọi giai đoạn.

**8. MAE 220,24 bp có nghĩa gì?** Độ lệch tuyệt đối trung bình là 2,2024 điểm phần trăm tỷ suất sinh lời. Ví dụ dự báo 0% nhưng thực tế tăng 2% tạo sai số 200 bp.

**9. RMSE khác gì MAE?** Bình phương sai số trước khi lấy trung bình và căn bậc hai khiến những lần dự báo lệch nhiều ảnh hưởng mạnh hơn.

**10. Tại sao có 1.260 dự báo?** Năm mã nhân bốn giai đoạn nhân 63 phiên. Mỗi phương pháp dự báo trên đúng các cặp mã và ngày đó.

**11. Các quan sát có độc lập không?** Không thể giả định như vậy. Các mã cùng chịu tác động thị trường và các cửa sổ huấn luyện giao nhau.

**12. Tại sao không thêm tin tức?** Chưa có kho tin lịch sử với thời điểm phát hành từng bài để chứng minh tin đã xuất hiện trước lúc dự báo.

**13. Có đảm bảo dữ liệu quá khứ không bị điều chỉnh lại?** Không. CSV là ảnh chụp lịch sử. Nếu cần mô phỏng chính xác thông tin từng thời điểm, phải có lịch sử các lần điều chỉnh.

**14. Có chứng minh chiến lược sinh lời không?** Chưa. Thí nghiệm đo sai số, chưa có quy tắc vào lệnh, dữ liệu khớp lệnh hoặc chi phí giao dịch.

**15. Bước tiếp theo nên làm gì?** Cố định tiêu chí đánh giá, tách thêm giai đoạn chưa xem và kiểm định trên nhiều mã. Nếu tinh chỉnh mô hình, chỉ dùng cửa sổ huấn luyện bên trong.

Khi phỏng vấn, hãy mô tả rõ phần bạn trực tiếp thực hiện, phần được hỗ trợ và những kiểm thử bạn đã tự chạy lại. Không nhận là đã chạy Kaggle nếu mới chạy cục bộ.

## Đối chiếu với bốn notebook gốc

- **RFR__.ipynb** từng dùng Close trong ngày để ước lượng Adj Close. Bản mới tính đặc trưng ở phiên t, kiểm tra tỷ suất của phiên kế tiếp trên năm mã và tách theo thời gian.
- **LSTM_.ipynb** vẫn dùng GOOG và hai tầng LSTM. Mỗi mẫu có 20 tỷ suất đã biết. Bộ chuẩn hóa chỉ học từ các cửa sổ huấn luyện của từng giai đoạn, sau đó đổi dự báo về đơn vị ban đầu.
- **correlation_analysis.ipynb** chuyển từ năm con số nhập tay sang ghép từng dự báo với giá trị thật của cùng ngày. Trên 252 phiên GOOG, LSTM có tương quan 0,094 với tỷ suất thực tế nhưng MAE là 194,15 bp, nhỉnh hơn sai số 194,00 bp của dự báo 0. Tương quan dương không đảm bảo dự báo chính xác hơn.
- **SA_.ipynb** giữ cách gắn nhãn theo dấu điểm TextBlob cho tiêu đề tiếng Anh về MSFT. Khi có tệp tin kèm thời điểm công bố, chương trình chuyển về UTC, loại tin trùng và tổng hợp theo ngày. Nếu không có dữ liệu, bỏ qua bước này. Không lấy tin sau giờ đóng cửa để giải thích dự báo trước đó.

**Vì sao không gộp kết quả LSTM vào số liệu năm mã?** LSTM chỉ được kiểm tra trên GOOG. So sánh trực tiếp với MAE gộp năm mã sẽ trộn các mức biến động khác nhau. Hãy dùng bảng goog_scores cho phần này. Random Forest còn có đặc trưng khối lượng nên không thể kết luận rằng khác biệt chỉ do kiến trúc mô hình.
