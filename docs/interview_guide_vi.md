# Hướng dẫn phỏng vấn: Financial Market Analytics and ML for Stock Trend Forecasting (TFMS)

Tài liệu này giúp bạn hiểu dự án từ đầu đến cuối và tự bảo vệ từng quyết định kỹ thuật. Mọi con số dưới đây lấy từ `reports/metrics/` sau khi chạy `notebooks/00_complete_analysis.ipynb`.

## 1. Dự án trong một câu

Dự án cũ báo cáo R² ≈ 0.9997 khi dự đoán giá cổ phiếu, nhưng con số đó đến từ rò rỉ dữ liệu. Bản nâng cấp kiểm chứng lại một cách nghiêm túc và cho thấy: **hướng đi của giá ngày mai gần như không dự báo được từ dữ liệu giá, nhưng độ biến động thì dự báo được, và điều đó hữu ích cho quản trị rủi ro.**

## 2. Code gốc làm gì và bản nâng cấp đã sửa gì

Bản nâng cấp xây trên chính code gốc (4 notebook trong `notebooks/legacy/`, giữ nguyên, chỉ gỡ API key). Mỗi phần gốc vẫn còn, được chạy lại sau khi sửa lỗi:

| Notebook gốc | Code gốc làm gì | Giữ nguyên | Đã sửa | Kết quả sau khi sửa |
|---|---|---|---|---|
| `RFR__.ipynb` | Random Forest + GridSearchCV (n_estimators 100/200/300 × min_samples_leaf 1/5/10), đầu vào Open/High/Low/Close/Volume/ngày, dự báo Adj Close | Mô hình, grid, đầu vào, mục tiêu | Đầu vào là dữ liệu **cùng ngày** với mục tiêu và chia ngẫu nhiên → dùng dữ liệu hôm trước, chia theo thời gian 80/20, CV bằng TimeSeriesSplit; thử thêm cùng mô hình dự báo lợi suất | MAPE 2,72% (mục tiêu giá) và 2,21% (mục tiêu lợi suất), so với 2,09% của "mai = hôm nay" |
| `LSTM_.ipynb` | 2 lớp LSTM(50) + Dense, lookback 1, 100 epoch, giá Close của GOOG | Kiến trúc, cách huấn luyện, lookback, mục tiêu, chia 80/20 | MinMaxScaler fit trên **toàn bộ chuỗi** (lộ dữ liệu test), bỏ sót ngày test đầu tiên, không có baseline → scaler chỉ fit trên train, chạy cho cả 5 mã, so với naive | MAPE trung bình 2,13% so với 2,09%; không mã nào khác naive có ý nghĩa thống kê (3 seed, kiểm định DM) |
| `correlation_analysis.ipynb` | Tương quan giữa 1 dự báo của mỗi phương pháp với giá thật, trên 5 mã (chỉ 5 điểm) | Ý tưởng so sánh các phương pháp bằng tương quan | Tính trên toàn bộ 157 ngày test của từng mã, cả trên giá và trên mức thay đổi | Tương quan giá 0,96–0,97 với **mọi** phương pháp, kể cả naive; tương quan thay đổi: LSTM 0,11, RF ≈ 0 |
| `SA_.ipynb` | Lấy tiêu đề tin MSFT từ NewsAPI, chấm TextBlob, gán nhãn | Hàm chấm TextBlob và quy tắc gán nhãn gốc | Key lấy từ biến môi trường; thêm căn thời điểm tin tức | Chỉ chạy khi có key; không báo cáo kết quả vì chưa có tin tức lịch sử có ngày |

Phần mở rộng thêm vào sau: kiểm tra chất lượng dữ liệu, EDA tài chính, SQL, benchmark 30 đặc trưng với XGBoost/LightGBM, phân loại hướng đi, dự báo biến động, backtest có phí.

**Chạy lại từng bước như bản gốc (notebook §13.0).** Notebook chạy lại toàn bộ các bước của từng notebook gốc theo đúng thứ tự (đọc dữ liệu, tạo đặc trưng, chia train/test, grid search, MAE/MSE/RMSE/R², scatter, residual, CV từng fold, train vs test, dự báo ngày mai, mô hình min_samples_leaf=10; LSTM: shapes, loss, scatter, dự đoán trước/sau inverse scaling, metrics, dự báo ngày mai, model summary; bảng và 3 biểu đồ tương quan; toàn bộ biểu đồ sentiment khi có key) ở hai chế độ đặt cạnh nhau: "gốc" (giữ nguyên lỗi) và "đã sửa". Chế độ gốc tái tạo đúng số bản gốc in ra: dự báo AAPL 150.89, shape LSTM (625,1,1)/(155,1,1), tương quan 0.999/0.999/−0.344. Hai chi tiết phát hiện thêm khi chạy lại: dự báo "ngày mai" của RF gốc rơi vào thứ Bảy 11/02/2023 (cộng 1 ngày, không theo lịch giao dịch), và dự báo "ngày mai" của LSTM gốc thực chất dùng giá ngày 08/02 nên là dự báo cho 09/02. Với n = 5, dự báo ngây thơ "giá đóng cửa cuối cùng" cũng có tương quan 0.999 và sai số trung bình thấp hơn cả RF lẫn LSTM.

**Cách nói khi phỏng vấn:** "Tôi bắt đầu từ chính notebook cũ của mình, giữ nguyên mô hình và tham số, chỉ sửa đúng các lỗi: dữ liệu cùng ngày, scaler fit trên cả test, và thiếu baseline. Sau khi sửa, cả Random Forest lẫn LSTM đều thua quy tắc 'giá mai bằng giá hôm nay'. Từ đó tôi mở rộng sang dự báo lợi suất, hướng đi và biến động."

## 3. Giải thích cho người mới bắt đầu

- **Dữ liệu:** giá mở cửa, cao nhất, thấp nhất, đóng cửa, giá đóng cửa điều chỉnh (Adj Close, đã tính cổ tức) và khối lượng giao dịch hằng ngày của 5 cổ phiếu AAPL, AMZN, GOOG, MSFT, TSLA từ 01/2020 đến 02/2023.
- **Lợi suất (return):** phần trăm thay đổi giá so với hôm trước. Ta dự báo lợi suất chứ không dự báo giá, vì giá là chuỗi không dừng (non-stationary): giá hôm nay gần như bằng giá hôm qua nên mô hình nào cũng có R² cao trên giá.
- **Random walk (bước ngẫu nhiên):** dự báo "giá ngày mai = giá hôm nay", tức lợi suất bằng 0. Đây là đối thủ chuẩn mà mọi mô hình phải thắng.
- **Biến động (volatility):** độ lớn dao động giá, không quan tâm lên hay xuống. Ở đây dùng |lợi suất| ngày mai làm đại diện.

## 4. Bài toán kinh doanh

Một nhóm đầu tư hoặc quản lý rủi ro cần biết: (1) mô hình có thật sự tốt hơn cách đơn giản nhất không, (2) tín hiệu có còn giá trị sau phí giao dịch không, (3) đại lượng nào dự báo được. Câu trả lời của dự án: dùng mô hình để **định cỡ vị thế theo rủi ro**, không dùng để đoán lên/xuống.

## 5. Kiến trúc và luồng xử lý

1. `data.py`: tìm dữ liệu (biến môi trường `TFMS_DATA_DIR`, `/kaggle/input/`, hoặc `data/raw/`), kiểm tra chất lượng, nạp thành bảng dài (Date, Ticker).
2. `analysis.py` + `sql/`: EDA tài chính và truy vấn SQL (SQLite có sẵn trong Python).
3. `features.py`: 30 đặc trưng, **tất cả dịch trễ 1 ngày** (dòng ngày t chỉ dùng thông tin đến hết ngày t−1).
4. `backtest.py`: chọn siêu tham số bằng cross-validation theo thời gian trên giai đoạn phát triển (03/2020–12/2021), sau đó walk-forward trên giai đoạn kiểm tra (01/2022–02/2023), cứ 21 ngày giao dịch huấn luyện lại một lần.
5. `metrics.py`: chỉ số và kiểm định thống kê (Diebold–Mariano, binomial).
6. `strategy.py`: backtest nghiên cứu có phí giao dịch.
7. `scripts/build_notebook.py`: sinh notebook Kaggle từ chính mã nguồn trong `src/`, test sẽ báo lỗi nếu hai bên lệch nhau.

## 6. Giải thích thuật toán

- **Chỉ báo kỹ thuật:** SMA/EMA (trung bình động đơn/giản và hàm mũ), RSI (sức mạnh tương đối 0–100, dùng làm mượt Wilder), MACD (chênh lệch EMA12 và EMA26, chia cho giá để so sánh giữa các mã), Bollinger %b (vị trí giá trong dải ±2 độ lệch chuẩn), ATR (biên độ dao động thực trung bình).
- **Linear/Ridge Regression:** hồi quy tuyến tính; Ridge thêm phạt L2 để giảm overfit. Grid chọn alpha = 1000, tức phạt rất mạnh, dấu hiệu là tín hiệu rất yếu.
- **Logistic Regression:** phân loại lên/xuống, chọn C = 0.01 (điều chuẩn mạnh).
- **Random Forest:** nhiều cây quyết định trên mẫu bootstrap rồi lấy trung bình. Không ngoại suy được ngoài khoảng giá đã thấy, điểm yếu khi dự báo giá theo xu hướng.
- **XGBoost/LightGBM:** gradient boosting, cây nông cộng dồn để sửa sai số. Grid chọn cây rất nông (max_depth 2, num_leaves 4) và learning rate nhỏ, lại là dấu hiệu tín hiệu yếu.
- **HAR (Heterogeneous Autoregressive, Corsi 2009):** hồi quy biến động tương lai theo biến động quá khứ ở 3 thang thời gian ngày, tuần, tháng. Đơn giản nhưng là chuẩn mực trong dự báo biến động.
- **Walk-forward:** mô phỏng thực tế, mỗi lần chỉ học từ quá khứ rồi dự báo khối tiếp theo.
- **Diebold–Mariano:** kiểm định xem chênh lệch sai số bình phương giữa hai mô hình có khác 0 một cách có ý nghĩa không. Thống kê âm = mô hình tốt hơn baseline. Dự án lấy trung bình chênh lệch theo ngày trước khi kiểm định vì 5 mã cùng ngày có sai số tương quan.
- **Kiểm định binomial:** độ chính xác có lớn hơn 50% (tung đồng xu) một cách có ý nghĩa không.
- **Volatility targeting:** tỷ trọng = min(1, 20% / biến động dự báo theo năm). Khi rủi ro dự báo cao thì giảm vị thế.

## 7. Lý do chọn công nghệ

- **pandas/scikit-learn/statsmodels:** đủ cho bài toán dạng bảng, có sẵn trên Kaggle.
- **SQLite thay vì DuckDB:** đi kèm Python nên chạy ở mọi nơi không cần cài thêm; hỗ trợ window function từ 3.25.
- **LSTM giữ đúng kiến trúc gốc** (TensorFlow/Keras, có sẵn trên Kaggle) và chạy ở §13.2. Không đưa LSTM vào benchmark gộp 30 đặc trưng vì chỉ khoảng 450 ngày phát triển mỗi mã, và LSTM gốc trung bình đã kém naive (không mã nào khác biệt có ý nghĩa).
- **Matplotlib/Seaborn thay Plotly:** ảnh tĩnh hiển thị được trực tiếp trên GitHub README.

## 8. Cách đọc các chỉ số

| Chỉ số | Ý nghĩa | Kết quả chính |
|---|---|---|
| MAE lợi suất | Sai số tuyệt đối trung bình (%) | Random walk 2.194%, mô hình tốt nhất XGBoost 2.222% (kém hơn) |
| R² trên lợi suất | Tỷ lệ phương sai giải thích được; âm = tệ hơn dự báo trung bình | Mọi mô hình âm (−0.011 đến −0.064) |
| Directional accuracy | % ngày đoán đúng dấu | 47–52%, quanh mức tung đồng xu |
| ROC AUC | Khả năng xếp hạng ngày tăng trên ngày giảm; 0.5 = ngẫu nhiên | Mô hình ML 0.465–0.470 |
| R² của |lợi suất| | Biến động giải thích được | HAR 0.081, hằng số −0.036 |
| Sharpe | Lợi suất trung bình / độ lệch chuẩn, năm hóa | Khi lợi suất âm, Sharpe không còn xếp hạng hợp lý |
| Max drawdown | Mức sụt giảm lớn nhất từ đỉnh | Volatility targeting −30.4% so với −46.4% của mua và giữ |

**Lưu ý quan trọng:** R² 0.081 nghe nhỏ, nhưng mục tiêu là |lợi suất| của một ngày, rất nhiễu. Trong tài chính, R² vài phần trăm trên dữ liệu ngày đã là tín hiệu có ý nghĩa nếu ổn định ngoài mẫu và có kiểm định.

## 9. Lỗi thường gặp (và dự án đã tránh thế nào)

1. **Dùng thông tin cùng ngày làm đặc trưng** (lỗi của bản cũ: Close dự báo Adj Close). Đã dịch trễ mọi đặc trưng và viết test.
2. **Chia ngẫu nhiên (shuffle) chuỗi thời gian.** Đã chia theo thời gian và walk-forward theo ngày.
3. **Fit scaler trên toàn bộ dữ liệu** (lỗi của LSTM cũ). Scaler nằm trong pipeline, fit lại mỗi bước.
4. **Chọn siêu tham số trên tập test.** Chỉ chọn trên giai đoạn phát triển.
5. **Đánh giá R² trên giá.** Random walk đã có R² 0.87–0.98, nên con số đó vô nghĩa.
6. **Quên baseline.** Dự án có 6 baseline.
7. **Dùng tin tức trước khi được công bố.** Hàm `align_news_to_trading_days` xử lý theo giờ đóng cửa 16:00 New York.
8. **So sánh nhiều mô hình rồi chọn p-value nhỏ nhất.** Quy tắc "previous direction" có p = 0.043 nhưng không qua hiệu chỉnh Bonferroni cho 6 mô hình (0.05/6 ≈ 0.008).

## 10. Hạn chế

5 cổ phiếu công nghệ lớn còn tồn tại (selection và survivorship bias), khoảng 3 năm dữ liệu, một giai đoạn kiểm tra duy nhất là thị trường giá xuống, dữ liệu ngày (không intraday), không có dữ liệu tin tức có ngày tháng nên chưa kiểm chứng sentiment, backtest đơn giản hóa (phí cố định, không trượt giá, không thuế).

## 11. Hướng cải tiến

Mở rộng dữ liệu (2010 đến nay, nhiều mã hơn, gồm cả mã bị hủy niêm yết), thêm realized volatility từ dữ liệu intraday, thêm dữ liệu tin tức có ngày tháng để thử VADER/FinBERT, dùng purged/embargoed CV cho kỳ hạn dài, kiểm tra volatility targeting trên nhiều giai đoạn.

## 12. Câu hỏi phỏng vấn và gợi ý trả lời

**1. Dự án này làm gì?**
Phân tích 5 cổ phiếu công nghệ 2020–2023 và kiểm tra nghiêm túc xem dự báo được gì. Kết luận: lợi suất và hướng đi ngày mai không thắng được random walk, nhưng biến động dự báo được (R² 0.081 ngoài mẫu) và dùng nó để định cỡ vị thế giảm được drawdown trong năm 2022.

**2. Tại sao bản cũ có R² 0.9997?**
Vì đặc trưng có Close cùng ngày, gần như bằng mục tiêu Adj Close; cộng thêm chia ngẫu nhiên. Khi chỉ dùng dữ liệu hôm trước, Random Forest còn thua quy tắc "giá hôm qua" ở cả 5 mã.

**3. Vì sao dự báo lợi suất thay vì giá?**
Giá không dừng (ADF p 0.10–0.56), lợi suất dừng (ADF p ≈ 0). Trên giá, random walk đã có R² rất cao nên không phân biệt được mô hình tốt và xấu.

**4. Walk-forward khác cross-validation thường thế nào?**
CV thường trộn ngẫu nhiên, mô hình học từ tương lai. Walk-forward luôn huấn luyện trên dữ liệu trước khối cần dự báo, huấn luyện lại định kỳ như khi vận hành thật.

**5. Làm sao bạn chắc không có leakage?**
Có test: nhân toàn bộ giá từ ngày t trở đi lên 2.5–3 lần, khẳng định không đặc trưng nào tại ngày t thay đổi. Một test khác kiểm tra ngày cuối của tập huấn luyện luôn nhỏ hơn ngày dự báo.

**6. Tại sao gộp 5 mã vào một mô hình?**
Thêm dữ liệu huấn luyện (khoảng 2,270 dòng thay vì 455). Chia theo ngày để mọi mã của cùng một ngày nằm cùng một phía.

**7. Diebold–Mariano là gì, tại sao không chỉ so MAE?**
MAE khác nhau một chút có thể do may rủi. DM kiểm định chênh lệch sai số có ý nghĩa thống kê không. Linear Regression kém hơn random walk có ý nghĩa (p = 0.008).

**8. Tại sao classifier dự đoán "lên" tới 80% số ngày?**
Giai đoạn huấn luyện có 55.5% ngày tăng; đặc trưng không mang tín hiệu nên mô hình học tỷ lệ nền. Giai đoạn kiểm tra chỉ 48.2% ngày tăng nên độ chính xác rơi xuống 46–47%. Đây là ví dụ thực tế của dịch chuyển phân phối (distribution shift).

**9. Có phải thị trường hiệu quả nên không dự báo được?**
Kết quả phù hợp với dạng yếu của giả thuyết thị trường hiệu quả cho cổ phiếu vốn hóa lớn, thanh khoản cao. Tuy nhiên tôi chỉ nói "không tìm thấy tín hiệu ổn định với dữ liệu và phương pháp này", không khẳng định chung cho mọi thị trường.

**10. Tại sao biến động lại dự báo được?**
Hiện tượng volatility clustering: tự tương quan của |lợi suất| dương (0.11–0.34 ở độ trễ 1) và giảm chậm; Ljung–Box trên lợi suất bình phương p ≈ 0 với cả 5 mã.

**11. HAR tốt bằng LightGBM 30 đặc trưng, bạn chọn cái nào?**
HAR: R² 0.081 so với 0.080, chỉ 6 đặc trưng, dễ giải thích, ổn định hơn. Độ phức tạp không mang lại gì thêm.

**12. Volatility targeting có Sharpe thấp hơn mua và giữ, sao bạn nói nó tốt hơn?**
Tôi không nói nó có hiệu quả điều chỉnh rủi ro tốt hơn. Khi lợi suất trung bình âm, giảm độ biến động làm Sharpe âm hơn, nên Sharpe không xếp hạng được trong giai đoạn lỗ. Kết quả đúng là: lỗ ít hơn (−20.8% so với −29.2%) và drawdown nhỏ hơn (−30.4% so với −46.4%) trong một thị trường giá xuống. Tôi đã kiểm tra thêm năm 2021 (thị trường tăng): volatility targeting vẫn giảm drawdown gần một nửa (−8.5% so với −14.7%), Sharpe cao hơn, đổi lại lợi nhuận thấp hơn.

**12b. Mô hình HAR dự báo biến động tốt hơn, vậy dùng nó để phân bổ vốn có tốt hơn không?**
Không, và đây là phát hiện tôi thấy giá trị nhất. Giai đoạn 1/2021 – 2/2023, quy tắc đơn giản dùng biến động 20 ngày gần nhất được +11.7% (Sharpe 0.39), còn quy tắc dùng dự báo HAR chỉ +1.9% (Sharpe 0.14). Bootstrap cho thấy chênh lệch có ý nghĩa. Lý do: tỷ trọng theo HAR thay đổi gấp khoảng 3 lần mỗi ngày, và chênh lệch vẫn còn khi bỏ phí giao dịch, nên độ nhạy của dự báo chỉ thêm nhiễu vào vị thế. Bài học: dự báo tốt hơn về mặt thống kê không tự động thành quyết định tốt hơn.

**13. Phí giao dịch ảnh hưởng thế nào?**
Đã thử 0, 5, 10, 20 bps; thứ hạng các chiến lược không đổi. Chiến lược theo mô hình hướng đi đổi vị thế khoảng 28% sleeve mỗi ngày nên chịu phí nhiều nhất.

**14. Permutation importance cho thấy gì?**
Mô hình biến động dựa chủ yếu vào ATR(14)/giá (xáo trộn làm MSE tăng 5.7%). Mô hình hướng đi: mọi đặc trưng dưới 0.2%, sai số lớn ngang hiệu ứng, tức không có tín hiệu.

**15. Phần sentiment của bản cũ đâu?**
Bản cũ lấy tiêu đề tin từ NewsAPI ở thời điểm chạy, không gắn ngày với giá lịch sử, rồi tính tương quan trên 5 điểm, nên không kết luận được gì; còn để lộ API key. Tôi giữ module sentiment và viết hàm căn thời điểm tin tức (có test), nhưng không báo cáo kết quả vì chưa có bộ dữ liệu tin tức có ngày tháng.

**16. SQL trong dự án dùng để làm gì?**
Bảng báo cáo: lợi suất theo tháng và xếp hạng (CTE, ROW_NUMBER, LAG, RANK), trung bình động và drawdown (AVG/MAX với cửa sổ), đột biến khối lượng, chuỗi ngày tăng liên tiếp (gaps-and-islands). Kết quả SQL được kiểm tra khớp với pandas trong test.

**17. Làm sao đảm bảo tái lập kết quả?**
Cố định seed, dữ liệu nằm trong repo, notebook chạy lại 2 lần cho kết quả giống hệt, chạy thêm trên pandas 2.2.3/scikit-learn 1.5.2 cũng giống (trừ Linear Regression lệch ở chữ số thứ 3), có CI.

**18. Nếu có thêm thời gian bạn làm gì?**
Thêm dữ liệu dài hơn và nhiều mã hơn, dùng realized volatility intraday, thử volatility targeting trên dữ liệu dài hơn (hiện mới có 2 giai đoạn: 2021 và 2022).

**19. Kết quả "không thắng baseline" có phải dự án thất bại?**
Không. Mục tiêu là đánh giá trung thực. Phát hiện rò rỉ dữ liệu, chứng minh bằng kiểm định rằng tín hiệu không tồn tại, và tìm ra đại lượng có thể dự báo được là kỹ năng quan trọng nhất của người làm dữ liệu trong tài chính.

**20. LSTM của bạn có tốt không?**
Tôi giữ đúng kiến trúc gốc, chỉ sửa scaler (trước đây fit trên cả tập test) và thêm baseline. Kết quả MAPE trung bình 2,13% so với 2,09% của naive. Với lookback 1 ngày, LSTM về cơ bản học cách lặp lại giá hôm qua; tương quan giá 0,97 trông rất đẹp nhưng naive cũng có 0,97. Tôi còn kiểm tra hai việc: huấn luyện lại với 3 seed (tính trung bình 5 mã, seed nào cũng thua naive, cả trên máy local lẫn Kaggle; nhưng xét từng mã thì kết quả đổi theo máy: trên Kaggle 3/15 lần chạy thắng naive, đều ở AAPL, vì TensorFlow không tái lập bit-for-bit giữa các máy), và kiểm định Diebold–Mariano theo từng mã (không mã nào khác biệt có ý nghĩa trên cả hai máy, p ≥ 0,08). Kết luận đúng là LSTM "không phân biệt được với việc chép giá hôm qua", chứ không phải "tệ hơn nhiều". Ngược lại, Random Forest gốc thua có ý nghĩa ở 4/5 mã.

**20b. Sao không dùng GARCH cho biến động?**
Tôi có so: GARCH(1,1) cho từng mã, ước lượng bằng maximum likelihood trên cửa sổ mở rộng, viết bằng numpy/scipy. GARCH thắng dự báo hằng số (R² 0,037, p = 0,041) và có độ bền α + β khoảng 0,94–1,00 như lý thuyết, nhưng mô hình HAR gộp 5 mã thắng GARCH (RMSE 1,944% so với 1,990%, p = 0,001), vì HAR dùng thêm biên độ trong ngày và biến động toàn thị trường.

**20c. Backtest một giai đoạn thì tin được bao nhiêu?**
Tôi dùng block bootstrap (khối 10 ngày, 2.000 lần lấy mẫu lại). Mức giảm drawdown của volatility targeting vững (khoảng tin cậy 95%: tốt hơn 7–26 điểm %), nhưng lợi thế về lợi nhuận thì không (−42 đến +24 điểm, dương trong 70% số lần). Nên tôi chỉ nói "giảm rủi ro trong giai đoạn này", không nói "lợi nhuận tốt hơn".

**21. Bạn đã đóng góp gì?**
Xem mục 14 bên dưới.

## 13. Giới thiệu dự án

**60 giây.** "Đây là dự án đại học của tôi về dự báo cổ phiếu. Bản đầu báo cáo R² 0.9997, nhưng khi xem lại tôi phát hiện đó là rò rỉ dữ liệu: mô hình được cho giá đóng cửa của chính ngày cần dự báo, còn LSTM thì fit scaler trên cả tập test. Tôi giữ nguyên Random Forest và LSTM gốc, chỉ sửa các lỗi đó: cả hai đều thua quy tắc 'giá mai bằng giá hôm nay'. Sau đó tôi mở rộng với walk-forward theo thời gian, chọn siêu tham số chỉ trên dữ liệu cũ, và so với random walk bằng kiểm định Diebold–Mariano. Trên 1,395 dự báo ngoài mẫu năm 2022, không mô hình nào, kể cả XGBoost và LightGBM, thắng được random walk về lợi suất hay hướng đi. Nhưng biến động thì dự báo được: một mô hình HAR đơn giản giải thích 8% phương sai, và dùng nó để định cỡ vị thế giúp giảm drawdown từ 46% xuống 30% trong năm 2022."

**3 phút.** Thêm vào bản 60 giây theo thứ tự: (1) dữ liệu và EDA: 5 mã, đuôi dày, biến động theo cụm, tương quan trung bình 0.63 và tăng khi thị trường giảm; (2) cách chống leakage: đặc trưng trễ 1 ngày có test, walk-forward theo ngày, scaler trong pipeline; (3) phân tích vì sao classifier thất bại: học tỷ lệ 55.5% ngày tăng rồi gặp thị trường chỉ có 48.2% ngày tăng; (4) backtest có phí, kèm giới hạn: một giai đoạn, Sharpe không cải thiện vì lợi suất âm; (5) phần kỹ thuật: package Python, 6 truy vấn SQL, 43 test, notebook đã chạy Run All trên Kaggle (CPU) trong khoảng 14 phút.

## 14. Trình bày đóng góp cá nhân trung thực

- Dự án gốc (bốn notebook, dữ liệu) là bài tập đại học của bạn, đưa lên GitHub ngày 15/11/2024. Hãy nói rõ bản gốc có lỗi rò rỉ dữ liệu.
- Bản nâng cấp tháng 12/2026 được thực hiện với sự hỗ trợ của trợ lý AI (Claude) trong việc viết mã, chạy thí nghiệm và viết tài liệu. Hãy trung thực nếu được hỏi, và quan trọng hơn là bạn phải tự giải thích được từng quyết định ở các mục trên. Trước khi phỏng vấn, hãy tự chạy lại notebook, đọc `src/tfms/features.py` và `src/tfms/backtest.py`, và thử sửa một tham số (ví dụ `step_days`) để thấy kết quả thay đổi thế nào.
- Không nói mô hình đã được triển khai hay tạo ra lợi nhuận thật: mọi kết quả là phân tích và mô phỏng trên dữ liệu lịch sử.
