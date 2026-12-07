# Test Scenarios

1. Downloader verifies the DOI and skips a file only when size and checksum match.
2. Downloader rejects a corrupted existing file and replaces it only after a full validated download.
3. EDA accepts the documented schema and surfaces missing, non-finite, duplicate, and irregular timestamp values.
4. FoG events and recording segments do not cross subject/session/task or timestamp-gap boundaries.
5. EDA runs reproducibly on the downloaded dataset and writes numeric summaries plus labeled 300 DPI PNG figures.
6. Git staging excludes all downloaded data and generated artifacts.
