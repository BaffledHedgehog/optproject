# Проект по оптимизации

**Продолжение от 30 декабря 2026 г.** [К обсуждению с научным руководителем, 4 страницы](PART3/Research/2026-12-fw/limits/tex/FW_update_ru.pdf).
[Два времени остановки](PART3/Research/2026-12-fw/limits/tex/FW_stopping_ru.pdf), [перезапуск на квадрате и симплексе](PART3/Research/2026-12-fw/limits/tex/FW_halving_ru.pdf), [пример без предела нормированной невязки](PART3/Research/2026-12-fw/limits/tex/FW_limits_ru.pdf).
[Все шесть записок и проверка вычислений](PART3/Research/2026-12-fw/limits/README.md).

**Исследование от 28 декабря 2026 г.** Геометрия грани и шаг по зазору Франк-Вульфа.
[Краткое изложение](PART3/Research/2026-12-fw/paper/FW_brief_checked_ru.pdf), [русская рукопись](PART3/Research/2026-12-fw/paper/FW_checked_ru.pdf),
[проверка доказательств](PART3/Research/2026-12-fw/paper/FW_proof_audit_ru.pdf), [данные и исходники](PART3/Research/2026-12-fw/README_RU.md).
Это отдельная рабочая редакция для обсуждения.

Текущая статья — **Certified Frank-Wolfe stopping under gradient-dependent
smoothness** от 3 декабря 2026 года.
Авторы: Yaroslav P. Lyakhov и Stepan A. Suvorov.

- [Статья на русском](PART3/Submission/2026-12-03-v21/paper_ru.pdf).
- [English paper](PART3/Submission/2026-12-03-v21/paper_en.pdf).
- [Ответ по рекомендациям профессора](PART3/Submission/2026-12-03-v21/RESPONSE_PROFESSOR.txt).
- [Исходники, данные и воспроизведение](PART3/Submission/2026-12-03-v21/README_RU.txt).

Основная модель гладкости зависит от нормы градиента. Приведены гарантии
остановки, полный подсчёт запросов, условия для неточного градиента и RSI,
а также пуассоновская регрессия с настоящим ℓ₁-штрафом. Модель через зазор
рассмотрена отдельно. Новое сравнение восьми правил включает 384 запуска
на 48 стартовых конфигурациях: 320 успешных и 64 исчерпавших бюджет.
Все случаи сохранены; общего практического превосходства не заявляется.

Проверить комплект и собрать архив из сохранённых материалов:

```powershell
cd PART3/Submission/2026-12-03-v21
python -m pip install -r requirements.txt
python verify_release.py
python package_release.py
```

Полный архив создаётся локально; в Git хранятся исходники, результаты и одна
копия каждого итогового PDF. [Структура PART3 и связанные исследования](PART3/README.md).

## Другие проекты

Эти материалы относятся к самостоятельным учебным работам.

| Материал | Назначение |
| --- | --- |
| [Ноутбук по функциям потерь](prototypeproject.ipynb.ipynb) | MSE и BCE при обучении через sigmoid, сравнение по 20 seed |
| [Отчёт](report.md) и [Word-версия](report.docx) | Результаты первой лабораторной работы |
| [Вторая часть](part2/report_part2.md) | Эксперименты с ослабленной гладкостью |
| [Теория второй части](part2/theory.md) | Постановки и предположения |
| [Обзор переводов](part2/articles_ru_index.md) | Источники по теме второй части |

Для первой работы: `pip install -r requirements.txt`, затем
`jupyter notebook prototypeproject.ipynb.ipynb`.
