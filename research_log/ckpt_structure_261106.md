# ckpt 폴더 구조 (2026-11-06)

`ori_vd_jepa_0/ckpt` 를 읽기만 해서 적은 것. ckpt 안의 파일은 바꾸지 않았다.

전체 6.0G (`du -sb` 6,432,264,223 B): 파일 25, 폴더 8, symlink 0. 쓰는 프로세스 1 (`lsof +D ckpt`: 측정 중인 python 이 `model.safetensors` 를 mmap 으로 열어 둠).

## 1. 폴더 구조

```text
ckpt/                                        6.0G
└── original_ckpt/                           6.0G   받은 가중치
    └── vjepa2-vitl-fpc64-256/               6.0G   HF facebook/vjepa2-vitl-fpc64-256 (commit b3c1679b, 2026-11-06 받음)
        ├── model.safetensors                1.3G   (1,303,947,864 B) VJEPA2Model 가중치 (ViT-L encoder + predictor) — 측정이 읽는 것
        ├── config.json                      785 B
        ├── video_preprocessor_config.json   1.3K
        ├── original/model.pth               5.1G   (5,127,726,842 B) 원본 pth — 코드가 읽지 않음
        ├── notebook.ipynb                   4.3K
        ├── notebook_finetuning.ipynb        545K
        ├── README.md, .gitattributes        3.2K, 1.5K
        └── .cache/huggingface/download/     받을 때 HF 가 남긴 .lock 8 (0 B) · .metadata 8 (commit·etag·시각), .gitignore 1 B
```

크기는 `du -sh` (GiB) / `ls -l` byte. 권한: `ckpt`·`original_ckpt` 755, 그 아래 폴더 775·파일 664 (`hf download` 가 만든 그대로, 쓰기 가능).

받은 명령 (ori_vd_jepa_0 에서, env vd): `hf download facebook/vjepa2-vitl-fpc64-256 --local-dir ckpt/original_ckpt/vjepa2-vitl-fpc64-256`

## 2. 코드가 쓰는 경로

| 경로 | 쓰는 곳 |
|---|---|
| `ckpt/original_ckpt/${MODEL}` (`MODEL=vjepa2-vitl-fpc64-256`) | `shells/jepa_score/online/_common.sh` → `measure.py --model_key` → `vjepa2_score.load_vjepa2` = `VJEPA2Model.from_pretrained(..., local_files_only=True)` (config.json + model.safetensors) |

`original/`, notebook 2개, README.md, `.cache/` 는 코드가 읽지 않는다. `fine_tuned_ckpt/` 는 아직 없다 (LoRA 학습 없음).

## 3. 확인이 필요한 것

| # | 항목 | 상태 |
|---|---|---|
| 1 | `original/model.pth` 5.1G | 안 쓰는 원본 pth. 지울지 사용자 답 대기 (11-06) |

## 4. 갱신 규칙

ckpt 에 파일·폴더를 추가·이동·삭제하면 (LoRA 학습 결과 포함) 이 문서와 아래 갱신 기록을 같이 고친다 (사용자 11-06).

## 5. 갱신 기록

| 날짜 | 바뀐 것 |
|---|---|
| 2026-11-06 | 처음 작성. `original_ckpt/vjepa2-vitl-fpc64-256` 받음 (hf download, commit b3c1679b, 6.0G) |

## 갱신 기록

- 2026-11-16: 폴더 재정리 (ori_memo 형식). ckpt 는 그대로. 오프라인 서버에 손으로 넣을 목록·sha256 은 `research_log/ckpt_structure_261116.md` (기계용 `utils_local/check/ckpt_manifest.json`, 확인 `bash shells/others/check/ckpt_check.sh`).
