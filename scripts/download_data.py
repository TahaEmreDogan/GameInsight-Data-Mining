"""Download the public Kaggle Steam CSV without retaining unrelated archive files."""
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile
import shutil

URL = "https://www.kaggle.com/api/v1/datasets/download/nikdavis/steam-store-games"

def main():
    target = Path(__file__).resolve().parents[1] / "data" / "raw" / "steam.csv"
    if target.exists():
        print(f"Dosya zaten mevcut: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "GameInsight/1.0"})
    with TemporaryFile() as archive:
        with urlopen(request, timeout=120) as response:
            shutil.copyfileobj(response, archive)
        archive.seek(0)
        with ZipFile(archive) as zipped:
            candidates = [n for n in zipped.namelist() if Path(n).name == "steam.csv"]
            if len(candidates) != 1:
                raise ValueError("Arşivde tek bir steam.csv bulunamadı.")
            with zipped.open(candidates[0]) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    print(f"İndirildi: {target}")

if __name__ == "__main__":
    main()
