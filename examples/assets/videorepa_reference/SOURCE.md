# VideoREPA reference videos (official release)

- Source: VideoREPA (NeurIPS 2025, arXiv 2505.23656) README, "Release generated videos of VideoREPA"
  -> Google Drive folder https://drive.google.com/drive/folders/1VnzNeyPXmH90khmzpjKjFMJKCUJ3DZZp
  (repo: github aHapBean/VideoREPA @ 8d581dc, local copy `utils_local/third_party/VideoREPA`)
- Downloaded: 2026-11-17. Listing by gdown 6.5.1 (`download_folder(skip_download=True)`); files fetched one by one by
  Drive id from `https://drive.usercontent.google.com/download?id=<id>&export=download` (gdown's own file fetch
  failed with "Cannot retrieve the public link" on most files, a plain GET worked). `.DS_Store` skipped.
  4 x 344 = 1376 mp4, about 528 MB total (VideoREPA_5B 116 MB, CogVideoX_5B 139 MB, VideoREPA_2B 130 MB, CogVideoX_2B 143 MB).
- License: the VideoREPA code is Apache-2.0 (`utils_local/third_party/VideoREPA/LICENSE`). The videos are the
  authors' own release on Google Drive; no separate license is stated for them. Use for research comparison only,
  do not redistribute.

## Folders

Each folder holds 344 mp4, one per VideoPhy prompt (`evaluation/videophy/videophy.txt`, = the 344 unique captions
of `evaluation/videophy/reference.csv`). File name = prompt with trailing "." removed and spaces -> "_" + ".mp4"
(same rule as `evaluation/videophy/generate_csv.py`).

| Folder | Drive folder id | What it is |
|---|---|---|
| `VideoREPA_5B/videophy/` | 1VcBliLyctpcZ3dfMZwqPsiNFRcN-ZVZ1 | VideoREPA fine-tuned CogVideoX-5B, VideoPhy prompts |
| `CogVideoX_5B/videophy/` | 1vLy_ypAwzGDJ6QIr1bTQ10sK0fMDbFeT | baseline CogVideoX-5B, VideoPhy prompts |
| `VideoREPA_2B/videophy/` | 1QK82lGbJT9U9Wa60CDA7dBq5IxeCHbak | VideoREPA fine-tuned CogVideoX-2B, VideoPhy prompts |
| `CogVideoX_2B/videophy/` | 13t9fe-mK3XG3vs_oA-xLOodUt2F2265w | baseline CogVideoX-2B, VideoPhy prompts |

## Other files

- `manifest.csv`: subfolder, file, drive_id, size, sha256 (one row per downloaded file)
- `drive_listing.json`: Drive file ids as listed at download time
- `captions_videophy.csv`: `video,caption` for `utils_local/physbench/videophy_eval.py --captions`
  (same file works for all four folders; caption = official `generate_csv.py` rule, trailing "." dropped)
