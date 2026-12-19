# ESP32 Word Predictor

A typing keyboard for the M5Stack CoreS3's touchscreen with a phone-style bar of five suggested next words. A 1.4 MB word model reads what you've typed and suggests the five likeliest next words; typing a letter or two narrows the bar to words that start with them. On everyday sentences it saves two-thirds of the taps, and it suggests in 62 ms, with nothing off the chip.

Try it in your browser, without a board: [jmclean/esp32-word-predictor-demo](https://huggingface.co/spaces/jmclean/esp32-word-predictor-demo). The page runs the board's own `words.bin` with the same arithmetic, so it suggests the same words.

The write-up: [Next-word suggestions for typing on an ESP32](https://dev.to/justinmclean/next-word-suggestions-for-typing-on-an-esp32-32mb).

## The model

The board's model file is in this repo: **`firmware/model/words.bin`** (1.5 MB), with `golden.txt`, the top five words after 12 sentence starts, to check a board against. The same files, with a model card and the full-precision weights (`word-predictor.safetensors`, 5.4 MB), are on Hugging Face: [jmclean/esp32-word-predictor](https://huggingface.co/jmclean/esp32-word-predictor).

It's a word-level LSTM: 10,000 words in as 96 numbers each, one LSTM layer of 256, a projection back to 96, then a score for every word against the same word table plus a per-word bias. That's 1,357,362 weights, 960,192 of them in the shared word table, rounded to 8 bits a row at a time.

It was trained on [SODA](https://huggingface.co/datasets/allenai/soda), 146,000 everyday dialogues (17.6 million words), with names swapped for NSW popular baby names in half the lines that use one, and 14,885 sentences naming Australian places from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb). The training script is not in this repo.

## Run it

With [PlatformIO](https://platformio.org), from the repo root:

```bash
cd firmware && pio run -t upload
```

Then put `firmware/model/words.bin` on the SD card at `/models/wordpred/words.bin`, or send it over USB with the app running (needs `pyserial`):

```bash
python -I tools/sd_upload.py
```

## Serial

USB at 115200 baud.

| Command | Effect |
|---|---|
| `next WORDS` | Print the top five words after WORDS and the time taken |
| `tap X Y` | Press the screen at X, Y and print the text and the bar |
| `simd off`, `simd on` | Switch the S3 vector code |
| `bench` | Time internal RAM against PSRAM |
| `stat`, `put` | Used by `tools/sd_upload.py` to copy `words.bin` onto the card |

## Making words.bin

`tools/export.py` writes `words.bin` and `golden.txt` from trained weights and the word lists:

```bash
python -I tools/export.py MODEL.pt tools/vocab.txt 96 256 firmware/model tools/au_spelling.txt tools/names.txt
```

- `tools/vocab.txt`: the 10,000 words in model order, as trained (American spelling).
- `tools/au_spelling.txt`: 112 one-for-one renames for the bar (color to colour, candy to lollies). The predictions don't change, only what the bar shows.
- `tools/names.txt`: people's names, shown only once two of their letters are typed.

## Measured

On 300 held-out SODA sentences (2,879 words), typed with the bar: a word in the bar costs one tap, otherwise letters are typed until it appears.

| | Full precision | 8-bit (board) |
|---|---|---|
| Right word in the bar before any letter | 59.4% | 59.3% |
| Taps saved with the bar alone | 41.5% | 41.4% |
| Taps saved with the bar and letters | 68.1% | 68.0% |

On the board, after each word the LSTM runs once and all 10,000 words are scored, 62 ms in all with the S3's vector instructions (74 ms in plain C). Typing a letter only filters the scores it already has.

## Files

| Path | What it is |
|---|---|
| `firmware/src/main.cpp` | Keyboard, suggestion bar, model, SD card and serial |
| `firmware/src/wp_dot.S` | S3 vector code for the 8-bit dot products |
| `firmware/model/` | `words.bin`, the board's model, and `golden.txt` |
| `tools/` | `export.py`, `sd_upload.py` and the word lists |
| `space/` | The browser demo on Hugging Face |

## Licences

- **Code** is MIT ([LICENSE](LICENSE)).
- **The model** is CC BY 4.0 ([MODEL_LICENSE](MODEL_LICENSE)). Trained on SODA (CC BY 4.0, [Kim et al., 2023](https://arxiv.org/abs/2212.10465)), FineWeb (ODC-By 1.0) and NSW popular baby names (data.nsw.gov.au).
