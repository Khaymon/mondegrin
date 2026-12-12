# Concurrent Audio Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ускорить первый прогон отчёта с DNSMOS и VAD и дать следующей независимой модели тот же путь подключения.

**Architecture:** Главный поток читает JSONL и готовит аудио. Реестр выбирает адаптеры по требованиям аспектов. Планировщик ограничивает число записей в работе и выдаёт задания однопоточным исполнителям по ресурсу.

**Tech Stack:** Python ≥3.13, concurrent.futures, NumPy, SoundFile, SciPy, ONNX Runtime, Silero VAD, Pydantic, unittest.

**Spec:** [Первый прогон аудиомоделей на датасете](../specs/2026-12-12-audio-inference-design.md)

## Global Constraints

- Сохранить CLI, YAML, выбор провайдера auto/cpu/cuda и импорт Requirement из mondegrin.analysis.
- Сохранить исходные строки, WER, исключения пустых эталонов, поля Record, интерфейсы score(path) и detect(path).
- Начальный лимит — четыре уникальных пути в работе. Кэш результатов живёт один вызов load.
- Использовать текущие параметры VAD, окна, дополнение и калибровку DNSMOS. Сравнить интервалы точно, оценки с абсолютным допуском 0,00001.

## Review Focus

- Короткое стерео с частотой 8 кГц — VAD получает длительность до дополнения DNSMOS (задача 1).
- Неактивная модель с отсутствующими весами — отчёт по другим аспектам работает (задачи 2 и 4).
- Медленный исполнитель — пятая уникальная запись ждёт до декодирования (задача 3).
- Повторы одного файла с разными текстами — общий инференс и отдельные строки отчёта (задача 4).
- Ошибка поздней строки JSONL при незавершённой ранней записи — сообщается самая ранняя проблемная строка (задача 4).

---

### 1. Общая подготовка аудио

**Файлы.** Изменить `src/mondegrin/audio.py`, `src/mondegrin/models/dnsmos.py`, `src/mondegrin/models/vad.py`. Добавить `tests/test_audio.py`.

**Интерфейс.** В audio.py определить хешируемый AudioFormat с полями rate и mono, константу MONO_16K и prepare_audio(path: Path, formats: Collection[AudioFormat]) -> dict[AudioFormat, np.ndarray]. rate=None сохраняет исходную частоту, mono=False сохраняет каналы. Для текущих адаптеров mono=True даёт одномерный float32. Добавить DNSMOS.score_samples(samples) -> DNSMOSScores и SileroVAD.detect_samples(samples) -> SpeechActivity.

- [ ] В test_prepare_shared_mono запросить MONO_16K дважды и исходное стерео. Для 800 стереокадров при 8 кГц проверить единственное чтение, форму, значения ресемплинга и запрет записи.

  ```python
  read.assert_called_once()
  self.assertEqual(prepared[native].shape, (800, 2))
  np.testing.assert_array_equal(prepared[MONO_16K], resample_poly(frames.mean(axis=1), 2, 1))
  self.assertFalse(prepared[MONO_16K].flags.writeable)
  ```

- [ ] Запустить `uv run python -m unittest discover -s tests -p test_audio.py`. Ожидать ошибку импорта нового интерфейса.
- [ ] Перенести чтение и преобразование в prepare_audio, сохранить проверку пустой записи и путь в ошибках. Методы с Path делегируют методам с массивом. Проверить, что после score_samples исходный массив сохранил длину 1600 и значения.
- [ ] Повторить тесты audio, затем выполнить `uv run python -m unittest discover -s tests`. Должны проходить существующие случаи MP3, короткого WAV, нескольких окон и пустого файла. Зафиксировать изменение отдельным коммитом.

### 2. Реестр независимых адаптеров

**Файлы.** Создать `src/mondegrin/models/registry.py` и `tests/test_model_registry.py`. Перенести туда Requirement из analysis.py с обратным импортом. Существующий последовательный load пока остаётся рабочим.

**Интерфейс.** REGISTRY связывает Requirement с фабрикой. build_adapters(requirements: Collection[Requirement]) -> list[Adapter] создаёт активные экземпляры. Каждый поддерживает input_format: AudioFormat, resource: Literal["cpu", "gpu"], fields: frozenset[str] и annotate(samples: np.ndarray) -> dict[str, object]. Обёртки используют методы задачи 1.

- [ ] В test_build_only_requested передать повторяющееся требование VAD. Проверить `vad_factory.assert_called_once_with()`, `dns_factory.assert_not_called()`. Подставить тестовую регистрацию и проверить, что фабрика работает без изменения диспетчера. Проверить ValueError для коллизии полей и для поля вне аннотаций Record.
- [ ] Запустить `uv run python -m unittest discover -s tests -p test_model_registry.py`. Ожидать ошибку импорта.
- [ ] Реализовать реестр. Для DNSMOS выбрать ресурс по session.get_providers() после инициализации и вернуть speech_quality_sig, background_noise_bak и overall_quality_ovrl. Для VAD вернуть speech_activity. Разрешить только объявленные поля аннотаций, исключив обязательные поля строки. Проверять соответствие ключей результата декларации адаптера.
- [ ] Повторить команду. Проверить отдельными случаями фактически активный CUDA и CPU при auto, существующий тест обязательного CUDA. Зафиксировать реестр и тесты отдельным коммитом.

### 3. Ограниченный параллельный инференс

**Файлы.** Создать `src/mondegrin/inference.py` и `tests/test_inference.py`.

**Интерфейс.** Контекстный менеджер InferencePool(adapters: Collection[Adapter], max_pending: int = 4) предоставляет submit(path: Path, line: int) -> None и finish() -> dict[Path, dict[str, object]]. Ошибка InferenceError несёт номер первой строки пути и исходную причину. Завершение с ошибкой парсера поддержать через finish(before_line: int | None = None), который в этом режиме проверяет только ранее принятые строки.

- [ ] Подставными адаптерами и threading.Event с ограниченным ожиданием проверить пересечение работы CPU и GPU, последовательность вызовов на одном ресурсе и отсутствие одновременных вызовов одной модели. Пока первые четыре пути удерживаются событиями, проверить `self.assertEqual(decode_count, 4)` при начавшемся submit пятого пути. После снятия блокировки и finish проверить `self.assertEqual(decode_count, 5)`. Дважды поставить один путь до завершения и после сбора результата, проверить один вызов каждой модели. Убедиться, что обе получили один объект массива.
- [ ] Запустить `uv run python -m unittest discover -s tests -p test_inference.py`. Ожидать ошибку импорта.
- [ ] Создать ThreadPoolExecutor(max_workers=1) на каждый активный ресурс. Главный поток до чтения нового файла освобождает место среди незавершённых путей, подготавливает уникальные форматы и отправляет задания. Готовые аннотации сохраняет отдельно от futures и буферов. При каждом submit проверяет завершённые задания. При сбое прекращает выдачу, учитывает ещё незавершённые более ранние пути, отменяет ожидающие более поздние задания и присоединяет потоки при выходе. Обработать сбой и на стадии prepare_audio.
- [ ] Повторить тесты. Для ошибок двух разных путей принудительно завершить более поздний первым и проверить номер ранней строки. Проверить выход из контекста и освобождение буферов после завершения пути. Зафиксировать планировщик и тесты.

### 4. Интеграция в load и CLI

**Файлы.** Изменить `src/mondegrin/analysis.py`, `tests/test_report.py`. Добавить `tests/test_analysis_inference.py`.

**Интерфейс.** Сохранить load(path, *, requirements=()) и результат (records, excluded). Использовать build_adapters и InferencePool из задач 2–3.

- [ ] Подать JSONL с пустой строкой, двумя разными текстами для одного пути и пустым эталоном. Проверить номера строк, тексты, ошибки выравнивания, число исключений и один вызов annotate. Отдельно проверить ноль декодирований при пустом наборе требований. В тесте конкурирующих ошибок задержать сбой модели для строки 2 до разбора испорченной строки 3 и проверить `self.assertRaisesRegex(ValueError, "line 2:")`.
- [ ] Перенести подмены моделей в test_report.py на фабрики реестра, сохранив проверки HTML, вызовов и выбора аспектов. Запустить `uv run python -m unittest discover -s tests`. Ожидать падения новых проверок интеграции.
- [ ] Сохранить _parse_row, исключение пустых эталонов, tqdm и align. Собирать данные строк в исходном порядке и передавать пути пулу. После finish формировать Record с аннотациями соответствующего пути. При ошибке парсера сначала запросить finish(before_line=line), затем сообщить выбранную ошибку с путём JSONL и строкой. Для пустого набора требований обойтись без пула. Удалить прежнюю диспетчеризацию двух моделей.
- [ ] Запустить полный unittest и `uv run --group lint ruff check src tests`. Проверить прохождение и записать причины пропусков тестов с реальными весами. Зафиксировать интеграцию отдельным коммитом.

### 5. Проверка первого прогона на GPU

**Входы.** Исходная ревизия e8c4615 и реализованная ветка, один CUDA-интерпретатор с зависимостями из README, одинаковые веса, абсолютные пути к выборке JSONL и config.yaml. Скрипты измерений и результаты хранить во временном каталоге.

- [ ] Взять выборку с короткими и длинными файлами. Зафиксировать модель CPU/GPU, версии пакетов, хеш весов, число записей и суммарную длительность. Подтвердить активный CUDAExecutionProvider при MONDEGRIN_DNSMOS_DEVICE=cuda. Убедиться по mondegrin.__file__, что в каждом случае импортируется нужная ревизия.
- [ ] Чередовать ревизии, по три свежих процесса на каждую, с одинаково прогретым файловым кэшем. Из каждого checkout выполнить `PYTHONPATH=src MONDEGRIN_DNSMOS_DEVICE=cuda /usr/bin/time -p "$CUDA_PYTHON" -c 'from mondegrin import main; main()' analyze "$DATASET" --config "$CONFIG" -o "$REPORT"`, где CUDA_PYTHON — абсолютный путь к интерпретатору. Использовать временные выходные файлы. Отдельно замерить perf_counter вокруг load с обоими требованиями.
- [ ] Сравнить возвращённые load модели Record построчно, исключения и WER точно. Для SIG, BAK и OVRL использовать `np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)`, для speech_activity — точное равенство.
- [ ] Представить сырые времена, медианы, разброс и отношение медиан полного прогона. Если выигрыш неотличим от разброса, измерить подготовку, VAD и DNSMOS по отдельности и указать ограничивающий этап. При отсутствии целевой GPU, весов или выборки оставить результат измерения открытым.
