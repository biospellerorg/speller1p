# Сборка BioSpeller и P300-LLM для Windows x64

На компьютере сборки нужны Git, Python 3.11 или новее, `uv` и доступ к репозиториям пакетов. Из корня `speller1p` запусти:

```powershell
python scripts/build_windows_bundle.py --p300-zip "C:\bci\p300_app-dev_cpu_sync.zip"
```

Готовый архив появится в `dist/BioSpeller-Windows.zip`. BioSpeller берётся из текущего коммита, а программа физиологов и обе обученные модели читаются из переданного ZIP. Для повторной сборки можно указать проверенный локальный архив Python через `--python-zip`.

На целевом ПК распакуй архив, запусти NeoRec с LSL и открой `start.bat`. Сборка включает собственный Python, Windows-библиотеки и веса моделей. Для автономной сессии выбери буквенную 4-грамму в BioSpeller и оставь ByT5 в P300-LLM выключенным. Остальные инструкции лежат в `README.txt` внутри архива.

## Сборка с KenLM

Из корня ветки `windows-bundle-kenlm` собери модуль для Windows x64 с CPython 3.12 и передай его упаковщику:

```powershell
uv run --no-project --with ziglang==0.15.2 python scripts/windows_bundle/build_kenlm_wheel.py
python scripts/build_windows_bundle.py --p300-zip "C:\bci\p300_app-dev_cpu_sync.zip" --kenlm-wheel dist/kenlm-0.3.0-cp312-cp312-win_amd64.whl
```

Упаковщик скачивает `lm.binary` и `unigrams.txt` из зафиксированной ревизии Hugging Face, проверяет SHA-256 и кладёт их вместе с `files.json` внутрь `dist/BioSpeller-Windows-KenLM.zip`. Исходные файлы весов занимают около 1,52 ГБ. Для сборки из уже скачанных файлов укажи их папку через `--kenlm-cache`.

На целевом ПК в этой сборке `start.bat` открывает окно оператора сразу с KenLM и выключенной галочкой скачивания. Для офлайн-сессии оставь ByT5 в P300-LLM выключенным.
