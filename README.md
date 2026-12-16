# TFMS · Next-session return forecasting

**Kaggle Run All.** With internet enabled and no input attached, the notebook downloads the public source data at commit `898dd2b46d` into temporary storage and verifies SHA-256. For an offline run, attach the original files under their original names.

**Does a random forest predict daily stock returns more accurately than assuming no change?** This [offline notebook](notebooks/00_complete_analysis.ipynb) compares three methods using the five historical CSVs already in this repository.

## Results on the original files

The zero-return forecast had the lowest pooled error. Random Forest beat it in 6 of 20 stock–period comparisons and had **7.07 basis points higher** pooled MAE. Retain the simple forecast as the benchmark for future research. The comparison measures forecast errors only.

| Model | Forecasts | MAE (bp) | RMSE (bp) |
|---|---:|---:|---:|
| Zero return | 1,260 | 220.24 | 296.55 |
| Expanding training mean | 1,260 | 221.03 | 297.93 |
| Random Forest | 1,260 | 227.31 | 300.89 |

![Forest minus zero MAE by ticker and test block. Negative values favor the forest.](reports/benchmark.png)

Each cell compares the same 63 dates. The forest never improved MAE for GOOG or MSFT. TSLA had the deepest drawdown (−73.6%) during the shared sample and the highest MAE across all three models. See [risk](reports/risk.csv), [per-symbol errors](reports/by_symbol.csv), [block errors](reports/by_block.csv) and [pooled errors](reports/pooled.csv).

## How this extends the four original notebooks

| Original | Preserved | Changes in the new notebook |
|---|---|---|
| [RFR__.ipynb](RFR__.ipynb) | Random Forest and the AAPL price history | Forecast next-session returns for five stocks with expanding windows. Remove the personal Windows path and shuffled split. |
| [LSTM_.ipynb](LSTM_.ipynb) | GOOG and two stacked TensorFlow LSTM layers | Use 20 trailing adjusted returns per sequence, scale using each training fold only and inverse-transform predictions. |
| [correlation_analysis.ipynb](correlation_analysis.ipynb) | Pearson correlation and scatter plots | Join actual and predicted GOOG returns by forecast date, target date and fold. Eliminate manual cross-stock price entries. |
| [SA_.ipynb](SA_.ipynb) | English MSFT titles, TextBlob polarity and three labels | Supply an optional timestamped CSV. Deduplicate, normalize to UTC and summarize daily counts and polarity without API credentials. |

### GOOG comparison on 252 matching dates

The [GOOG results](reports/goog_scores.csv) show that the LSTM (194.15 bp MAE) was close to the zero benchmark (194.00 bp) while the forest reached 204.92 bp. The [Pearson coefficients](reports/goog_correlations.csv) against observed returns were 0.094 for the LSTM and −0.020 for the forest. Neither measure establishes profitability. The recurrent model uses price history alone, while the forest also uses volume. This comparison covers the two complete pipelines and cannot isolate the contribution of network architecture.

![GOOG forecast and observation scatter plots](reports/goog_scatter.png)

### Optional news export

The stock CSVs suffice for all price experiments. To reproduce the sentiment workflow, set NEWS_CSV in the first code cell to a local CSV with columns symbol, published_at (ISO 8601 timestamp ending in Z or a UTC offset) and title. Use English MSFT titles. The analysis excludes other tickers and refuses missing time zones. Each daily score includes all headlines for that UTC date, even after the close, so scores stay separate from forecasting. There is no historical news benchmark here. Only the parsing, deduplication and polarity logic were tested with synthetic headlines.

## Reproduce the analysis

1. Import [00_complete_analysis.ipynb](notebooks/00_complete_analysis.ipynb) into Kaggle. Attach AAPL.csv, AMZN.csv, GOOG.csv, MSFT.csv and TSLA.csv together in a single private input folder if you have permission to use them there. Required fields are Date (YYYY-MM-DD), Adj Close and Volume.
2. Select CPU and Run All. The notebook searches under /kaggle/input. Set DATA_DIR explicitly if multiple copies exist. No credentials or downloads are required for this analysis.
3. Inspect /kaggle/working/tfms_outputs for CSV tables, per-date predictions and three PNGs. Local runs write to tfms_outputs in the working directory. Each run replaces the generated files.

Locally, start Jupyter from this repository and run all cells. The eight regression tests also run independently from the repository root.

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
python -m jupyter notebook notebooks/00_complete_analysis.ipynb
```

**Validation scope.** Validated with nbformat and executed all code cells sequentially in a fresh local Python 3.12 process against the original files. Kaggle V1 completed in 88.6 seconds on 16 December 2026. Pooled Forest MAE was 227.30 bp on Kaggle versus 227.31 locally. GOOG LSTM MAE was 194.15 bp against 194.00 bp for zero. Timestamped news was unavailable, so the optional sentiment step was skipped. This run used TensorFlow CPU 2.20 and Keras 3.16. Small numerical differences are possible across versions and hardware.

## Why use a separate benchmark?

The original RFR__.ipynb uses a shuffled split and includes the same session's Close when estimating Adj Close. LSTM_.ipynb scales before splitting. The new forest benchmark uses trailing returns over 1, 5 and 20 sessions, trailing volatility and relative volume. It excludes news from prediction because the files lack a matching point-in-time archive. The original notebooks remain available for comparison.

- **Coverage** — 3,913 source rows from [the original snapshot](https://github.com/huynd2174/TFMS/tree/898dd2b46dd5b72c888b3f064cd23abb8294de00). TSLA begins later, leaving 777 shared dates from 2020-01-13 to 2023-02-10. Data provenance beyond this snapshot and redistribution rights are unverified.
- **Evaluation** — Four 63-session expanding-window tests per stock with a one-row gap, covering target dates 2022-02-10 to 2023-02-10. Forecasts use information through each session's close. One basis point equals 0.01 percentage points.
- **Limits** — Adjusted values may reflect later revisions. Errors share market conditions, and the historical sample covers only five stocks. Results do not establish profitability or generalize to new periods without further testing.

[Hướng dẫn phỏng vấn bằng tiếng Việt](docs/interview_guide_vi.md)

---

## Original project notes · Tiếng Việt

## Giới thiệu

TFMS là một hệ thống phân tích và dự đoán thị trường chứng khoán sử dụng các phương pháp học máy và phân tích dữ liệu. Dự án này tích hợp nhiều kỹ thuật khác nhau để phân tích giá cổ phiếu, bao gồm mô hình dự đoán dựa trên học sâu (LSTM), học máy truyền thống (Random Forest), phân tích tương quan và phân tích quan điểm từ tin tức thị trường.

Hệ thống được thiết kế để hỗ trợ các nhà đầu tư và nhà phân tích tài chính trong việc đưa ra quyết định dựa trên dữ liệu, bằng cách cung cấp các công cụ dự đoán và phân tích đa chiều về thị trường chứng khoán.

## Cấu trúc dự án

Dự án bao gồm các thành phần chính sau:

- **Dữ liệu cổ phiếu**: Các file CSV chứa dữ liệu lịch sử giá cổ phiếu của các công ty công nghệ lớn (AAPL, AMZN, GOOG, MSFT, TSLA)
- **Mô hình dự đoán**: Các notebook Jupyter triển khai các mô hình dự đoán khác nhau
- **Phân tích tương quan**: Công cụ phân tích mối quan hệ giữa các phương pháp dự đoán và giá thực tế
- **Phân tích quan điểm**: Hệ thống phân tích quan điểm từ tin tức thị trường liên quan đến các cổ phiếu

### Cấu trúc file

```
TFMS/
├── AAPL.csv              # Dữ liệu lịch sử cổ phiếu Apple
├── AMZN.csv              # Dữ liệu lịch sử cổ phiếu Amazon
├── GOOG.csv              # Dữ liệu lịch sử cổ phiếu Google
├── MSFT.csv              # Dữ liệu lịch sử cổ phiếu Microsoft
├── TSLA.csv              # Dữ liệu lịch sử cổ phiếu Tesla
├── LSTM_.ipynb           # Mô hình dự đoán sử dụng LSTM
├── RFR__.ipynb           # Mô hình dự đoán sử dụng Random Forest
├── SA_.ipynb             # Phân tích quan điểm từ tin tức
└── correlation_analysis.ipynb  # Phân tích tương quan giữa các phương pháp
```

## Tính năng chính

### 1. Dự đoán giá cổ phiếu sử dụng LSTM

Mô hình LSTM (Long Short-Term Memory) được triển khai để dự đoán giá cổ phiếu dựa trên dữ liệu lịch sử. Quá trình này bao gồm:

- Chuẩn hóa dữ liệu sử dụng MinMaxScaler
- Tạo chuỗi dữ liệu với độ dài lookback để học các mẫu thời gian
- Xây dựng và huấn luyện mô hình LSTM với các tham số tối ưu
- Đánh giá hiệu suất mô hình sử dụng R-squared và trực quan hóa kết quả

### 2. Dự đoán giá cổ phiếu sử dụng Random Forest

Mô hình Random Forest Regressor được sử dụng như một phương pháp thay thế để dự đoán giá cổ phiếu:

- Xử lý và chuẩn bị dữ liệu đầu vào
- Tạo các tính năng từ dữ liệu lịch sử
- Huấn luyện mô hình Random Forest với tối ưu hóa siêu tham số
- So sánh kết quả dự đoán với giá thực tế

### 3. Phân tích quan điểm từ tin tức thị trường

Hệ thống phân tích quan điểm (Sentiment Analysis) được triển khai để đánh giá tác động của tin tức đến thị trường:

- Thu thập tin tức liên quan đến các công ty cổ phiếu thông qua NewsAPI
- Phân tích quan điểm của các tiêu đề tin tức sử dụng TextBlob
- Phân loại tin tức thành tích cực, tiêu cực hoặc trung tính
- Tính điểm quan điểm tổng hợp để đánh giá xu hướng thị trường

### 4. Phân tích tương quan

Công cụ phân tích tương quan giúp đánh giá hiệu quả của các phương pháp dự đoán:

- So sánh kết quả dự đoán từ LSTM, Random Forest và phân tích quan điểm
- Tính toán hệ số tương quan giữa các phương pháp và giá thực tế
- Trực quan hóa mối quan hệ thông qua biểu đồ scatter plot
- Đánh giá phương pháp nào có độ chính xác cao nhất

## Cài đặt và sử dụng

### Yêu cầu hệ thống

- Python 3.6+
- Jupyter Notebook
- Các thư viện: pandas, numpy, matplotlib, seaborn, scikit-learn, keras, tensorflow, textblob, newsapi-python

### Cài đặt thư viện

```bash
pip install pandas numpy matplotlib seaborn scikit-learn keras tensorflow textblob newsapi-python
```

### Sử dụng

1. Clone repository về máy:
```bash
git clone https://github.com/huynd2174/TFMS.git
cd TFMS
```

2. Mở và chạy các notebook Jupyter:
```bash
jupyter notebook
```

3. Chạy từng notebook theo thứ tự sau để có kết quả tốt nhất:
   - `correlation_analysis.ipynb` - Để hiểu tổng quan về dữ liệu
   - `LSTM_.ipynb` - Để xây dựng và đánh giá mô hình LSTM
   - `RFR__.ipynb` - Để xây dựng và đánh giá mô hình Random Forest
   - `SA_.ipynb` - Để thực hiện phân tích quan điểm từ tin tức

## Phương pháp và kỹ thuật

### Xử lý dữ liệu

- **Chuẩn hóa dữ liệu**: Sử dụng MinMaxScaler để đưa dữ liệu về khoảng [0,1]
- **Tạo chuỗi thời gian**: Chuyển đổi dữ liệu thành chuỗi có độ dài lookback để phát hiện mẫu
- **Chia tập dữ liệu**: Phân chia dữ liệu thành tập huấn luyện và tập kiểm tra

### Mô hình LSTM

- Mô hình LSTM được xây dựng với 2 lớp LSTM (50 đơn vị) và 1 lớp Dense
- Sử dụng hàm tối ưu Adam và hàm mất mát mean_squared_error
- Huấn luyện trong 100 epochs với batch_size=32
- Đánh giá bằng R-squared để đo lường độ chính xác

### Mô hình Random Forest

- Sử dụng RandomForestRegressor từ scikit-learn
- Tối ưu hóa siêu tham số thông qua GridSearchCV
- Đánh giá bằng mean_squared_error và R-squared

### Phân tích quan điểm

- Sử dụng NewsAPI để thu thập tin tức liên quan đến cổ phiếu
- Áp dụng TextBlob để phân tích quan điểm của tiêu đề tin tức
- Phân loại quan điểm dựa trên giá trị polarity

### Phân tích tương quan

- Tính toán hệ số tương quan Pearson giữa các phương pháp dự đoán và giá thực tế
- Trực quan hóa mối quan hệ bằng scatter plot
- So sánh hiệu suất của các phương pháp khác nhau

## Kết luận

TFMS cung cấp một bộ công cụ toàn diện để phân tích và dự đoán thị trường chứng khoán, kết hợp nhiều phương pháp khác nhau để đạt được cái nhìn đa chiều về thị trường. Hệ thống này có thể được sử dụng bởi các nhà đầu tư, nhà phân tích tài chính, hoặc bất kỳ ai quan tâm đến việc dự đoán xu hướng thị trường chứng khoán dựa trên dữ liệu lịch sử và phân tích tin tức.

## Tác giả

- [huynd2174](https://github.com/huynd2174)

