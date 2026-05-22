import io
import urllib.request
import zipfile
from pathlib import Path

CMN_ENG_URL = "https://www.manythings.org/anki/cmn-eng.zip"
SAMPLE_PATH = Path(__file__).parent / "sample_cmn_eng.tsv"


def _parse_manythings_line(line):
    """
    解析 manythings/Tatoeba 格式的一行语料。
    行格式: 英文 \\t 中文 \\t 版权信息

    输入: line (str) — 文件中的一行文本
    输出: (chinese, english) (tuple[str, str]) | None
          成功时返回 (中文, 英文)，无效行返回 None
    """
    parts = line.split("\t")
    if len(parts) < 2:
        return None
    english, chinese = parts[0].strip(), parts[1].strip()
    if not english or not chinese:
        return None
    return chinese, english


def _parse_local_line(line):
    """
    解析本地内置 TSV 格式的一行语料。
    行格式: 中文 \\t 英文

    输入: line (str) — 文件中的一行文本
    输出: (chinese, english) (tuple[str, str]) | None
          成功时返回 (中文, 英文)，无效行返回 None
    """
    parts = line.split("\t")
    if len(parts) < 2:
        return None
    chinese, english = parts[0].strip(), parts[1].strip()
    if not chinese or not english:
        return None
    return chinese, english


def load_local_pairs(path=SAMPLE_PATH, max_samples=None):
    """
    从本地 TSV 文件读取汉英平行句对。
    跳过空行和以 # 开头的注释行。

    输入:
        path (Path | str) — 语料文件路径，默认 sample_cmn_eng.tsv
        max_samples (int | None) — 最多读取条数，None 表示全部
    输出:
        pairs (list[tuple[str, str]]) — [(中文, 英文), ...]
    """
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pair = _parse_local_line(line)
            if pair is not None:
                pairs.append(pair)
            if max_samples is not None and len(pairs) >= max_samples:
                break
    return pairs


def download_cmn_eng_pairs(max_samples=3000, cache_dir=None):
    """
    下载 Tatoeba 汉英语料 (cmn-eng.zip) 并缓存到本地，再解析为句对。
    首次下载后写入 data/raw/cmn-eng.tsv，之后直接读缓存。

    输入:
        max_samples (int | None) — 最多返回条数，None 表示全部
        cache_dir (Path | str | None) — 缓存目录，默认 data/raw/
    输出:
        pairs (list[tuple[str, str]]) — [(中文, 英文), ...]
    """
    cache_dir = Path(cache_dir or Path(__file__).parent / "raw")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "cmn-eng.tsv"

    if not cache_file.exists():
        req = urllib.request.Request(
            CMN_ENG_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; slldformer/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            txt_name = next(name for name in zf.namelist() if name.endswith(".txt"))
            cache_file.write_bytes(zf.read(txt_name))

    pairs = []
    with open(cache_file, encoding="utf-8") as f:
        for line in f:
            pair = _parse_manythings_line(line)
            if pair is not None:
                pairs.append(pair)
            if max_samples is not None and len(pairs) >= max_samples:
                break
    return pairs


def load_cmn_eng_pairs(max_samples=3000, use_download=True):
    """
    加载汉英平行语料的统一入口（训练脚本调用此函数）。
    优先尝试下载 Tatoeba 语料；失败则回退到内置 sample_cmn_eng.tsv。

    输入:
        max_samples (int | None) — 最多返回条数
        use_download (bool) — 是否尝试下载在线语料
    输出:
        pairs (list[tuple[str, str]]) — [(中文, 英文), ...]
    """
    if use_download:
        pairs = download_cmn_eng_pairs(max_samples=max_samples)
        if pairs:
            return pairs

    return load_local_pairs(max_samples=max_samples)
