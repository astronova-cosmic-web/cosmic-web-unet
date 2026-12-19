# progress

Progress reports for the team and the advisor.

- [`progress-report_2026-11-28.pdf`](progress-report_2026-11-28.pdf): 4 A4 pages. It is a **snapshot from 28 November 2026**, written while #37 and #38 were still in review; everything it lists as open up to #44 has since been merged. For the current state, see [`results/`](../../results/README.md) and the issues.
- [`make_report.py`](make_report.py) generates the PDF with ReportLab:

```bash
pip install reportlab
python reports/progress/make_report.py reports/progress/progress-report_<date>.pdf
```

It uses Noto Serif, Noto Sans and Consolas from `C:\Windows\Fonts` (Windows). For an update, edit the text in the script, change the date in the title and header, and write a new dated PDF instead of overwriting the old one.
