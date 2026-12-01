# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Chử Thị Ánh · **MSSV:** 2A202603360 
**Provider/model:** OpenAI-compatible qua OpenRouter. Đã thử DeepSeek V4.1 Flash, Gemini 2.5 Flash Lite, Liquid LFM miễn phí, ERNIE Flash miễn phí và Gemma miễn phí; chưa có cấu hình hoàn tất benchmark.

> **Ghi chú khi nộp bài:** Tài khoản API không đủ credit để hoàn tất thí nghiệm LLM (HTTP 402). Các model miễn phí đã thử cũng trả rỗng hoặc gặp giới hạn nhà cung cấp (HTTP 429). Vì vậy, bài nộp trình bày kết quả offline và mẫu trích xuất đã thực hiện; không có benchmark đầy đủ 6 hệ thống × 25 câu. Những mục chưa đo không được thay bằng số 0 hay kết quả stub. Bằng chứng được lưu trong [REPORT_EVIDENCE.json](REPORT_EVIDENCE.json), vì các artifact chi tiết dưới `out/` bị Git ignore.

## 0. Đọc repo

Các hệ thống dùng chung bộ câu hỏi và hàm sinh câu trả lời với model strong, giúp kiểm soát ảnh hưởng của generator khi so sánh retrieval. Trong `kb/llm.py`, mỗi thread có `Usage` riêng qua `threading.local()`. `imap()` hợp nhất usage của worker vào thread gọi dưới lock. Benchmark lấy usage trước khi chấm điểm nên loại chi phí judge khỏi chi phí trả lời. Cache phát lại usage và thời gian LLM ban đầu: chi phí ước tính không đồng nghĩa với số tiền thực trả khi chạy lại bằng cache.

Metadata trang gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`; loader bổ sung `slug`, `markdown`. Liên kết hỗ trợ agent điều hướng và tạo cạnh đồ thị; `next` tạo cạnh `NEXT`, còn symbol tạo node API và cạnh `MENTIONS`/`MEMBER_OF`. Một trường được loader giữ lại không có nghĩa mọi hệ thống đều sử dụng trường đó.

Bộ đề có 13 câu `single_hop`, 4 `multi_hop`, 2 `aggregation`, 3 `cross_component`, 1 `conflict`, 2 `unanswerable`. Giả thuyết ban đầu: flat khó hơn ở câu ghép nhiều nguồn hoặc phát hiện mâu thuẫn vì top-k chunk có thể thiếu một phần bằng chứng. Giả thuyết này chưa được kiểm chứng bằng benchmark.

## 1. Khám phá corpus

Thống kê trực tiếp từ 110 trang bằng `load_pages()`:

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| examples | 13 | about | 5 |
| graph-nexus | 3 | basics | 8 |
| best-practices | 7 | features | 12 |
| installing | 10 | integrations | 6 |
| timeline-js | 24 | timeline-react | 21 |
| site | 1 | **Tổng** | **110** |

Theo số ký tự `markdown` sau loader, trang ngắn nhất là `examples-teammessages` (105), dài nhất là `graph-nexus-timeline-js-api` (41.246). Top symbol, tính mỗi symbol tối đa một lần/trang: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Graph.neighbours` (6), `Chart.options` (6). Kiểm tra trực tiếp Jaccard shingle 5 từ, ngưỡng 0,5 giữa các trang khác section, tìm được **16 cặp gần trùng**; bộ dedup cũng ánh xạ 16 bản sao về trang gốc. Danh sách cặp nằm trong tệp bằng chứng.

Độ dài trang chênh lệch lớn khiến cắt cố định có thể tách điều kiện sử dụng khỏi API hoặc ví dụ. Nội dung gần trùng có thể chiếm nhiều vị trí top-k. Thông tin tính năng và phụ thuộc nằm ở nhiều trang; mâu thuẫn PDF cho thấy tìm đúng chủ đề vẫn chưa bảo đảm đủ bằng chứng.

## 2. Chunking, BM25, flat RAG

Đã chạy offline bằng `Retriever(..., use_embeddings=False)`, lấy top-6 chunk trên năm câu đầu. Fixed tạo 499 chunk, heading tạo 808 chunk. “Đủ gold” nghĩa là tập slug của top-6 chứa tất cả gold page.

| Câu | Gold page (bỏ tiền tố `graph-nexus-`) | fixed đủ gold? | heading đủ gold? |
|---|---|---|---|
| q01 | integrations-webgl | Có | Có |
| q02 | integrations-webgl | Có | Có |
| q03 | basics-layout-basics | Có | Có |
| q04 | basics-combos; basics-layout-basics | Có | Có |
| q05 | features-self-links | Có | Có |

Cả hai đạt page recall trung bình 100% trên năm câu đầu. Mở rộng phép đo ra toàn bộ 23 câu có gold page, fixed đạt **92,03%**, heading đạt **93,48%**. Khác biệt chỉ ở q11: fixed lấy 2/3 gold page, heading lấy đủ 3/3; hai câu unanswerable không tham gia trung bình recall. Heading tăng 1,45 điểm phần trăm về recall, nhưng chưa đo được tác động lên accuracy. Kết quả chi tiết lưu ở `out/chunking_comparison.json`.

Heading giữ cấu trúc mục; breadcrumb bổ sung tên trang/mục cho đoạn thiếu ngữ cảnh. Tokenizer tách camelCase và tên có dấu chấm, giúp câu hỏi tự nhiên khớp API như `setMapMode`. RRF cộng `1/(60 + rank)` để hợp nhất thứ hạng BM25 và embedding khi embedding bật; thí nghiệm trên không dùng embedding.

Bootstrap theo cặp trên 23 câu có gold (1.000 lần lấy mẫu có hoàn lại, seed 17) cho chênh lệch recall heading − fixed là **+1,45 điểm phần trăm**, khoảng percentile 95% **[0; +4,35] điểm phần trăm**. Khoảng chứa 0 nên chưa đủ bằng chứng về ưu thế recall ổn định trên các câu hỏi tương tự. Chênh lệch trong mẫu chỉ đến từ q11. Đây là bootstrap **recall retrieval**, không phải bootstrap accuracy của sáu hệ thống. Kết quả và phương pháp tái lập lưu tại `OFFLINE_ANALYSIS.json` và `scripts/analyze_report_offline.py`.

## 3. Agentic loop

Code search ban đầu, gọi judge tầng fast để xác định evidence đủ hay thiếu, rồi chọn `search`, `open_page`, `follow_links` hoặc `answer`. Judge chuẩn hóa JSON và có fallback khi parse lỗi. Vòng lặp dừng khi chọn trả lời, hết ngân sách bước hoặc không thêm evidence; đối số rỗng cũng làm dừng. Mặc định tối đa 4 bước, evidence giới hạn 14.000 ký tự, nội dung mở trang giới hạn 5.000 ký tự.

| Trường hợp cần kiểm tra | Số bước, hành động và lý do dừng |
|---|---|
| Đủ context ngay bước đầu | Chưa có trace thực nghiệm |
| Cần follow_links | Chưa có trace thực nghiệm |
| q24 hoặc q25 | Chưa có trace thực nghiệm |

Theo code, agentic thêm tối đa 4 lời gọi judge so với một lần generate của flat; mức tăng token/chi phí thực tế chưa đo. `follow_links` chỉ cung cấp danh sách trang, nên có thể cần bước mở trang tiếp theo. Judge lỗi và fallback sang trả lời không chứng minh ngữ cảnh đã đủ.

## 4. Compiled wiki

`out/index_costs.json` ghi nhận 110 trang, 22 chủ đề, 16 bản sao gần trùng, 122 lời gọi LLM, 199.068 token vào, 46.341 token ra, 323,3 giây LLM và chi phí ước tính **0,3737 USD**. Mức giá lúc index chưa được xác minh; đây là chi phí theo cấu hình lần chạy.

Artifact ghi `conflict_lines = 0`; kiểm tra wiki chưa thấy dòng `CONFLICT:`. Tuy nhiên, trang gốc `graph-nexus-features-pdf-export` nói PDF writer tích hợp sẵn, không cần cài thêm. Ngược lại, `graph-nexus-integrations-third-party-libraries` nói PDF export dùng PDFKit và có thể dùng SVG-to-PDFKit; `graph-nexus-about-security` cũng nêu yêu cầu plugin PDFKit. Wiki hiện tại chưa biểu diễn mâu thuẫn theo định dạng yêu cầu, nên chưa thể kết luận phát hiện mâu thuẫn thành công.

Kiểm tra `out/page_notes.json` xác nhận cả hai nhận định trái ngược vẫn được giữ trong facts: nguồn PDF nói writer tích hợp sẵn, nguồn third-party nói dùng PDFKit. Vì vậy, không thể quy lỗi cho bước ghi chú đã làm mất cả hai phía; cần kiểm tra đầu ra compiler và việc gom facts. Nhiều article wiki hiện tại rỗng, nên thống kê chi phí lịch sử không chứng minh index wiki có nội dung sử dụng được. Lượt dựng lại chưa hoàn tất vì API không sẵn sàng.

## 5. Knowledge graph

Thống kê từ `out/graph.json`: **398 node, 1.398 cạnh**.

| Loại node | Số lượng | Quan hệ | Số cạnh / lớp |
|---|---:|---|---|
| Page | 110 | IN_SECTION | 110 / deterministic |
| Section | 11 | LINKS_TO | 347 / deterministic |
| Symbol | 266 | NEXT | 95 / deterministic |
| Object | 11 | MENTIONS | 434 / deterministic |
| | | MEMBER_OF | 256 / deterministic |
| | | RELATED | 156 / derived |

Đồ thị hiện có 1.242 cạnh deterministic, 156 cạnh derived và **không có cạnh lớp LLM**. Chưa có thống kê trích xuất trên toàn corpus hoặc ba triple hữu ích nhất từ graph hoàn chỉnh. Graph hiện hỗ trợ điều hướng theo liên kết và symbol, nhưng chưa đủ để đánh giá lợi ích lớp trích xuất ngữ nghĩa. Mẫu trích xuất bị ngắt được phân tích riêng bên dưới.

Một lượt trích xuất bằng Gemini bị ngắt sau **17/110 trang**: 108 ứng viên, giữ 99, loại 4 vì cấu trúc/ontology (**3,70%**) và 5 vì evidence (**4,63%**), tính trên 108 ứng viên. Đây chỉ là mẫu trang đầu theo thứ tự corpus, không đại diện toàn bộ 110 trang và chưa được ghép thành graph cuối. Dữ liệu nằm trong `out/partial_gemini_run/`.

Ba triple có ích trong mẫu, đã đối chiếu mô tả trên trang gốc (không phải xếp hạng trên graph đầy đủ):

| Triple | Nguồn và ý nghĩa |
|---|---|
| `aggregateLinks —CONFIGURED_BY→ aggregateBy` | `examples-aggregatedlinks`: gộp link theo thuộc tính tùy chỉnh. |
| `aggregateLinks —CONFIGURED_BY→ aggregateByDirection` | `examples-aggregatedlinks`: tách nhóm link theo hướng. |
| `borderRadius —PART_OF→ Custom shaped nodes` | `examples-advancednodestyles`: tùy chọn bo góc cho node chữ nhật. |

Ví dụ triple sai lọt bộ lọc: `aggregateLinks —DEFAULT_IS→ None`, nguồn `examples-aggregatedlinks`. Evidence chỉ nói dùng `aggregateBy` để gộp link theo thuộc tính và `aggregateByDirection` để tách theo hướng, không nêu giá trị mặc định của `aggregateLinks`. Evidence có trong trang nhưng không chứng minh quan hệ được suy ra. Vì vậy, kiểm tra khớp evidence chỉ xác nhận sự hiện diện của câu trích, chưa kiểm tra semantic entailment.

## 6. GraphRAG

Seed gồm entity/symbol khớp câu hỏi và trang từ top-3 chunk BM25. BFS mở rộng hai chiều tối đa 2 hop, bỏ `IN_SECTION`, `NEXT`, `MEMBER_OF`. Node không phải seed có bậc trên 40 được giữ nhưng không mở rộng tiếp. Context giới hạn 40 fact và đoạn văn từ tối đa 6 trang; hybrid bổ sung chunk retrieval.

Đã sửa lỗi truyền sai thứ tự đối số cho `_edge_score()` trong `textualize()`, vốn gây `AttributeError` khi chấm điểm fact. Sau sửa, đo q11 trên graph deterministic + derived hiện có:

| Cấu hình | Node | Cạnh | Gold page xuất hiện trong context |
|---|---:|---:|---:|
| Hub cut-off 40 | 22 | 35 | 3/3 |
| Bỏ cut-off | 122 | 181 | 2/3 |

Context có cut-off chứa cả PDF Export, Security và Third-party Libraries. Khi bỏ cut-off, số node tăng 5,55 lần nhưng trang Security không còn trong danh sách nguồn được đưa vào context. Flat heading top-6 cũng lấy đủ 3/3 trang gold. Kết quả cho thấy mở rộng nhiều hơn có thể làm giảm độ phủ nguồn sau bước giới hạn/xếp hạng context; chưa đo được tác động đến accuracy. Số liệu lưu ở `out/q11_offline_ablation.json`; đây chưa phải ablation trên graph có lớp LLM đầy đủ.

Subgraph có cut-off chạm tới 19 page node, gồm cả ba gold page; danh sách đầy đủ nằm ở trường `q11_cutoff40_reached_pages` trong tệp bằng chứng. Cần phân biệt page node được chạm tới với trang được trích trong context: không phải mọi trang trong subgraph đều được generator đọc.

## 7. Benchmark và kiểm chứng

Chưa có bảng kết quả 6 hệ thống × 25 câu hoặc tệp `out/benchmark.md` hợp lệ. Accuracy, recall của sáu hệ thống, latency, token, chi phí mỗi câu và thứ hạng theo loại câu **chưa đo**. Recall BM25 ở mục 2 là phép đo retrieval offline riêng. Chưa xác định được trường hợp recall cao mà vẫn sai hoặc mức đồng ý khi kiểm tra tay 5 câu.

Page recall được tính bằng `|retrieved ∩ gold| / |gold|`; câu không có gold trả về `None`, không tham gia trung bình recall. Accuracy là trung bình điểm judge 0/0,5/1, không chỉ là tỉ lệ câu hoàn toàn đúng. Recall cao chưa bảo đảm accuracy cao: đoạn được lấy có thể thiếu điều kiện hoặc generator bỏ qua mâu thuẫn.

Điểm hòa vốn so với flat: `N = ceil(C_index / (c_flat − c_system))` khi `c_flat > c_system`, với chi phí mỗi câu lấy trên cùng tập câu và cách định giá. Wiki hiện có tử số 0,3737 USD nhưng thiếu chi phí truy vấn để tính N. Nếu chi phí mỗi câu không thấp hơn flat, không có hòa vốn về tiền theo mô hình này. Graph chưa có chi phí index đầy đủ.

Có thể phân tích độ nhạy với chi phí wiki lịch sử 0,3737 USD như sau; mức tiết kiệm trong bảng là **giả định**, không phải số đo benchmark:

| Tiết kiệm giả định so với flat (USD/câu) | Số câu để bù chi phí index wiki |
|---|---:|
| 0,0001 | 3.737 |
| 0,0005 | 748 |
| 0,001 | 374 |
| 0,005 | 75 |
| 0,01 | 38 |

Bảng chỉ mô tả ngưỡng kinh tế nếu đạt được mức tiết kiệm tương ứng; không chứng minh wiki rẻ hơn flat hoặc có chất lượng tương đương. Chi phí index lịch sử chưa được đối chiếu hóa đơn/giá nhà cung cấp và chưa bảo đảm index sử dụng được, nên không phải dự báo chi phí triển khai. Chưa tính điểm hòa vốn graph vì thiếu tử số và chi phí truy vấn.

Rà soát offline không tìm thấy bản ghi benchmark hợp lệ để kiểm tra judge. Năm trường hợp được chuẩn bị là q01 (single-hop), q06 (multi-hop), q11 (mâu thuẫn), q14 (cross-component), q24 (unanswerable), nhưng đều thiếu câu trả lời và điểm judge đã lưu. **Số câu có thể đối chiếu hiện tại: 0/5; tỉ lệ đồng ý: chưa xác định**, không phải 0%. Không dùng đáp án tham chiếu để tự tạo câu trả lời hệ thống rồi coi là kết quả thực nghiệm. Bootstrap accuracy cũng chưa tính được vì không có cặp điểm hợp lệ. Các trạng thái này được ghi riêng trong `OFFLINE_ANALYSIS.json`.

Kiểm tra offline sau các sửa lỗi bằng `python -m pytest -q --basetemp=out/report_final_check`: **20 passed**. Lần chạy mặc định gặp lỗi quyền khi dọn thư mục temp; dùng temp trong workspace chạy thành công. Test không thay thế benchmark LLM.

Các lượt thử API: DeepSeek nhiều lần trả rỗng khi chạm ngân sách output; Gemini tạo được dữ liệu cho 17 trang rồi báo HTTP 402; Liquid và ERNIE trả rỗng ở bước trích xuất dù smoke test ngắn có thể thành công; Gemma báo HTTP 429. Không đưa lượt lỗi hoặc kết quả stub vào bảng benchmark chính. Client đã được sửa để không cache nội dung rỗng, bỏ qua cache rỗng cũ và dừng ngay với lỗi xác thực/credit 401/402/403. Cần endpoint hoạt động ổn định để hoàn tất 150 lượt, trace agentic, bootstrap và kiểm tra judge.

Khi bổ sung benchmark, cần kiểm tra tay 5 câu và báo số lần đồng ý với judge. Judge cùng model với generator có nguy cơ thiên lệch theo cách diễn đạt hoặc độ dài. Bộ đề chỉ có 25 câu, các nhóm nhỏ; nên bootstrap theo cặp câu hỏi 1.000 lần để tính khoảng tin cậy 95% cho chênh lệch điểm. Khoảng chứa 0 chưa cung cấp đủ bằng chứng hệ thống nào hơn. Giá token và ảnh hưởng cache cần được công bố khi diễn giải chi phí, latency.

**Các phần còn thiếu do giới hạn tài nguyên:** ba trace agentic và chi phí thực tế; dựng lại wiki và graph LLM đầy đủ; benchmark 150 lượt; kiểm tra judge trên năm câu; bootstrap và điểm hòa vốn bằng số liệu truy vấn. Mẫu 17 trang và kết quả offline không thay thế các yêu cầu này. Bản commit lưu tiến độ và giới hạn thực nghiệm, chưa đáp ứng điều kiện benchmark đầy đủ trong `Rubric.md`/`SUBMISSION.md`.

## 8. Khuyến nghị

Với tài liệu SDK thực tế, flat BM25 với heading là baseline hợp lý để bắt đầu: không cần biên dịch LLM trước truy vấn và đạt recall 93,48% trên 23 câu có gold, cao hơn fixed 1,45 điểm phần trăm trong phép đo này. Khoảng tin cậy chênh lệch recall chứa 0 và chưa có accuracy, nên chưa thể kết luận hệ thống trả lời tốt hơn. Ablation q11 ủng hộ giữ hub cut-off vì mở rộng thêm làm tăng subgraph nhưng mất một nguồn gold trong context. Phân tích độ nhạy cho thấy khả năng bù chi phí wiki phụ thuộc mạnh vào tiết kiệm mỗi câu; wiki và lớp LLM của graph vẫn cần hoàn tất và benchmark trước khi quyết định đầu tư.
