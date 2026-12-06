# Vendored from torch-piazzi

These files draw the benchmark pages. They are copied unchanged from
[torch-piazzi](https://github.com/cai4cai/torch-piazzi) at commit
[`5d4c03f`](https://github.com/cai4cai/torch-piazzi/tree/5d4c03f8bcd3e165e57154dfe16339bab95a6275),
under the Apache License 2.0 (`LICENSE`, the same licence as this repository):

| File | Upstream path |
|---|---|
| `report.js` | `src/piazzi/benchmark/_assets/report.js` |
| `report.css` | `src/piazzi/benchmark/_assets/report.css` |
| `benchmark-reports.js` | `docs/_static/benchmark-reports.js` |

`scripts/build_site.py` ports the Python that feeds them (torch-piazzi's
`src/piazzi/benchmark/_report.py` and the `benchmark-reports` directive of its
`docs/conf.py`). Do not edit these files here: change them upstream, then copy
them again, from a clone in `local_sandbox/torch-piazzi`:

```bash
git -C local_sandbox/torch-piazzi show <commit>:src/piazzi/benchmark/_assets/report.js > docs/site/vendor/torch-piazzi/report.js
git -C local_sandbox/torch-piazzi show <commit>:src/piazzi/benchmark/_assets/report.css > docs/site/vendor/torch-piazzi/report.css
git -C local_sandbox/torch-piazzi show <commit>:docs/_static/benchmark-reports.js > docs/site/vendor/torch-piazzi/benchmark-reports.js
```

Then update the commit above, check `_report.py` for changes to port to
`scripts/build_site.py` (the data that `report.js` reads, `report_data`), and
look at the pages locally (`docs/benchmarks/README.md`).
