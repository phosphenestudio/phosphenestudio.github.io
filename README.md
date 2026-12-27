# Phosphene Studio

Сайт-портфолио: https://phosphenestudio.github.io

- `site.json`: разделы и работы, порядок там равен порядку на сайте. `cover`: обложка раздела (один id или три для веера).
- `full/<id>.webp`: полный размер, `thumb/<id>.webp`: превью. У работ `pair` слева «до», справа «после», `w` и `h` это размер одной половины.
- `video/<id>.mp4`: ролики, до 50 МБ.
- Добавить работу: программой «Портфолио» или `python3 tools/add.py --help` (нужны opencv и Pillow).
