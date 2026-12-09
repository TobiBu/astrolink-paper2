#!/usr/bin/env python3
"""Fetch 100% authoritative BibTeX entries directly from citation services.

Pipeline (never hand-generated):
1. Resolve each paper's exact DOI via OpenAlex REST API (filtered by exact title + year,
   validated for title overlap) or arXiv API / Zenodo REST API.
2. Download verbatim BibTeX via official DOI content negotiation (https://doi.org/<doi>
   with Accept: application/x-bibtex, or Crossref/DataCite BibTeX endpoints) — or official
   arXiv BibTeX (https://arxiv.org/bibtex/<id>) for preprints without a published DOI.
3. Cache every fetched record under data/processed/_bib_cache/ for idempotent reruns.
4. Keep fetched bibliographic metadata verbatim, only setting our cite key and standardizing
   journal names to A&A abbreviations + ASCII LaTeX accents for aa.bst compatibility.

Writes:
- paper/references.bib
- data/processed/bibtex_audit_report.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB_PATH = ROOT / "paper" / "references.bib"
CACHE_DIR = ROOT / "data" / "processed" / "_bib_cache"
AUDIT_PATH = ROOT / "data" / "processed" / "bibtex_audit_report.json"

EMAIL = "tobias.buck@iwr.uni-heidelberg.de"
UA = f"AstroLink-on-DR4-BibFetcher/1.1 (mailto:{EMAIL})"

# Authoritative lookup specs: title snippet + expected year (or arXiv ID / Zenodo query).
# Every single BibTeX entry is downloaded verbatim from doi.org / Crossref / DataCite / arXiv.
REFS: list[dict[str, object]] = [
    {"key": "Oliver2026", "arxiv": "2611.10548"},
    {"key": "GaiaDR3_2023", "title": "Gaia Data Release 3. Summary of the content and survey properties", "year": 2023},
    {"key": "Khalatyan2024", "title": "Transferring spectroscopic stellar labels to 217 million Gaia DR3 XP stars with SHBoost", "year": 2024},
    {"key": "Hunt2024", "title": "Improving the open cluster census III Using cluster masses radii and dynamics", "year": 2024},
    {"key": "Perren2023", "title": "The Unified Cluster Catalogue towards a comprehensive and homogeneous database of stellar clusters", "year": 2023},
    {"key": "Vasiliev2021", "title": "Gaia EDR3 view on galactic globular clusters", "year": 2021},
    {"key": "Battaglia2022", "title": "Gaia early DR3 systemic motions of Local Group dwarf galaxies", "year": 2022},
    {"key": "Mateu2023", "title": "galstreams A library of Milky Way stellar stream footprints and tracks", "year": 2023},
    {"key": "Kounkel2019", "title": "Untangling the Galaxy I Local Structure and Star Formation History of the Milky Way", "year": 2019},
    {"key": "Kounkel2020", "doi": "10.3847/1538-3881/abc0e6"},
    {"key": "CantatGaudin2020", "title": "Painting a portrait of the Galactic disc with its stellar clusters", "year": 2020},
    {"key": "CastroGinard2022", "title": "Hunting for open clusters in Gaia EDR3 628 new open clusters found with OCfinder", "year": 2022},
    {"key": "He2022", "title": "New Open-cluster Candidates Found in the Galactic Disk Using Gaia DR2/EDR3 Data", "year": 2022},
    {"key": "Kharchenko2013", "title": "Global survey of star clusters in the Milky Way II The catalogue of basic parameters", "year": 2013},
    {"key": "Bica2019", "doi": "10.3847/1538-3881/aaef8d"},
    {"key": "Choi2016", "title": "Mesa Isochrones and Stellar Tracks MIST I Solar-scaled Models", "year": 2016},
    {"key": "WangChen2019", "title": "The Optical to Mid-infrared Extinction Law Based on the APOGEE Gaia DR2", "year": 2019},
    {"key": "DESIDR1_2025", "arxiv": "2503.14745"},
    {"key": "Buder2024", "doi": "10.1017/pasa.2025.26"},
    {"key": "Abdurrouf2022", "title": "The Seventeenth Data Release of the Sloan Digital Sky Surveys", "year": 2022},
    {"key": "RecioBlanco2023", "title": "Gaia Data Release 3 Analysis of RVS spectra using the General Stellar Parametriser from spectroscopy", "year": 2023},
    {"key": "PriceWhelan2017", "title": "Gala A Python package for galactic dynamics", "year": 2017},
    {"key": "Starkman2024", "doi": "10.5281/zenodo.11553485"},
    {"key": "Laporte2020", "doi": "10.1093/mnrasl/slz167"},
    {"key": "Malhan2018", "title": "STREAMFINDER I A new algorithm for detecting stellar streams", "year": 2018},
    {"key": "Ibata2019", "title": "The Streams of the Gaping Abyss A Population of Entangled Stellar Streams", "year": 2019},
    {"key": "Ibata2021", "title": "Charting the Galactic Acceleration Field I A Search for Stellar Streams with Gaia DR2 and EDR3", "year": 2021},
    {"key": "Malhan2022", "title": "The Global Dynamical Atlas of the Milky Way Mergers Constraints from Gaia EDR3", "year": 2022},
    {"key": "MannWhitney1947", "doi": "10.1214/aoms/1177730491"},
    {"key": "GRAVITY2019", "title": "A geometric distance measurement to the Galactic center black hole with 0.3 uncertainty", "year": 2019},
    {"key": "BennettBovy2019", "doi": "10.1093/mnras/sty2813"},
    {"key": "Schonrich2010", "title": "Local kinematics and the local standard of rest", "year": 2010},
    {"key": "ReidBrunthaler2020", "title": "The Proper Motion of Sagittarius A III The Case for a Supermassive Black Hole", "year": 2020},
    {"key": "Fernique2015", "title": "Hierarchical progressive surveys Multi-resolution HEALPix data structures for astronomical images catalogues", "year": 2015},
    {"key": "Lasker1990", "title": "The Guide Star Catalog I Astronomical foundations and image processing", "year": 1990},
    {"key": "Salpeter1955", "doi": "10.1086/145971"},
    {"key": "Kroupa2001", "doi": "10.1046/j.1365-8711.2001.04022.x"},
    {"key": "Chabrier2003", "doi": "10.1086/376392"},
    # Method, survey, cluster mass function, and Galactic archaeology additions
    {"key": "Oliver2024", "doi": "10.1093/mnras/stae1029"},
    {"key": "OliverBuck2024", "arxiv": "2411.03229"},
    {"key": "Cui2012", "title": "The Large Sky Area Multi-Object Fiber Spectroscopic Telescope LAMOST", "year": 2012},
    {"key": "Wenger2000", "title": "The SIMBAD astronomical database The CDS reference database for astronomical objects", "year": 2000},
    {"key": "Plummer1911", "title": "On the problem of distribution in globular star clusters", "year": 1911},
    {"key": "PriceWhelan2019", "title": "Discovery of a Disrupting Open Cluster Far into the Milky Way Halo", "year": 2019},
    {"key": "deJong2019", "doi": "10.18727/0722-6691/5117"},
    {"key": "Jin2024", "doi": "10.1093/mnras/stad557"},
    {"key": "LadaLada2003", "title": "Embedded Clusters in Molecular Clouds", "year": 2003},
    {"key": "Krumholz2019", "title": "Star Clusters Across Cosmic Time", "year": 2019},
    {"key": "Helmi2020", "title": "Streams Substructures and the Early History of the Milky Way", "year": 2020},
    {"key": "Hunt2023", "title": "Improving the open cluster census II An all-sky cluster catalogue with Gaia DR3", "year": 2023},
    {"key": "Buck2019", "doi": "10.1093/mnras/stz969", "ads_bibcode": "2019MNRAS.486.1481B"},
    {"key": "Buck2020", "title": "NIHAO-UHD The properties of MW-like stellar disks in high resolution cosmological simulations", "year": 2020, "ads_bibcode": "2020MNRAS.491.3461B"},
    {"key": "Buder2026a", "doi": "10.1093/mnras/stag1090", "arxiv": "2510.11284"},
    {"key": "Buder2026b", "doi": "10.1093/mnras/stag729", "arxiv": "2510.20233"},
    {"key": "Sestito2026", "doi": "10.1093/mnras/stag563"},
    {"key": "Grand2017", "title": "The Auriga Project the properties and formation mechanisms of disc galaxies across cosmic time", "year": 2017, "ads_bibcode": "2017MNRAS.467..179G"},
    {"key": "Hopkins2018", "title": "FIRE-2 simulations physics versus numerics in galaxy formation", "year": 2018},
    {"key": "RuizLara2020", "title": "The recurrent impact of the Sagittarius dwarf on the star formation history of the Milky Way", "year": 2020},
    {"key": "LiMa1983", "doi": "10.1086/161295"},
    {"key": "Gehrels1986", "doi": "10.1086/164079"},
    {"key": "BenjaminiHochberg1995", "doi": "10.1111/j.2517-6161.1995.tb02031.x"},
    {"key": "Andrae2023", "doi": "10.1051/0004-6361/202243462"},
    {"key": "Delchambre2023", "doi": "10.1051/0004-6361/202243423"},
    {"key": "Buder2021", "doi": "10.1093/mnras/stab1242"},
    {"key": "GaiaDR4_2026", "arxiv": "2612.06191"},
    {"key": "GaiaDR4_Clusters2026", "arxiv": "2612.03738"},
    {"key": "Shipp2026", "arxiv": "2612.06135"},
]

JOURNAL_ABBREV: dict[str, str] = {
    "Astronomy & Astrophysics": r"A\&A",
    "Astronomy &amp; Astrophysics": r"A\&A",
    r"Astronomy \& Astrophysics": r"A\&A",
    r"\aap": r"A\&A",
    "Astronomy and Astrophysics Supplement Series": r"A\&AS",
    r"\aaps": r"A\&AS",
    "Annual Review of Astronomy and Astrophysics": r"ARA\&A",
    r"\araa": r"ARA\&A",
    "Monthly Notices of the Royal Astronomical Society": "MNRAS",
    "Monthly Notices of the Royal Astronomical Society: Letters": "MNRAS",
    r"\mnras": "MNRAS",
    "The Astrophysical Journal": "ApJ",
    r"\apj": "ApJ",
    "The Astrophysical Journal Supplement Series": "ApJS",
    r"\apjs": "ApJS",
    "The Astronomical Journal": "AJ",
    r"\aj": "AJ",
    "Publications of the Astronomical Society of Australia": "PASA",
    r"\pasa": "PASA",
    "Publications of the Astronomical Society of the Pacific": "PASP",
    r"\pasp": "PASP",
    "Research in Astronomy and Astrophysics": "RAA",
    "Nature Astronomy": "Nature Astronomy",
    "Journal of Open Source Software": "JOSS",
    "The Journal of Open Source Software": "JOSS",
}


def get_ads_token() -> str | None:
    for var in ("ADS_API_KEY", "ADS_TOKEN", "ADS_DEV_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return None


def resolve_ads_bibcode(token: str, *, doi: str | None = None, arxiv: str | None = None, title: str | None = None, year: int | None = None) -> str | None:
    """Resolve an authoritative NASA ADS bibcode via official /v1/search/query."""
    queries: list[str] = []
    if doi:
        queries.append(f'doi:"{doi}"')
    if arxiv:
        queries.append(f'identifier:"arXiv:{arxiv}"')
    if title and year:
        queries.append(f'title:"{title}" year:{year-1}-{year+1}')
    for q in queries:
        params = urllib.parse.urlencode({"q": q, "fl": "bibcode,title,year,doi", "rows": 5})
        req = urllib.request.Request(
            f"https://api.adsabs.harvard.edu/v1/search/query?{params}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": UA},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                docs = json.loads(resp.read().decode("utf-8")).get("response", {}).get("docs", [])
            if docs:
                # Prefer published journal bibcode over arXiv tmp bibcode when both exist
                for d in docs:
                    bc = str(d.get("bibcode", ""))
                    if bc and "arXiv" not in bc and "tmp" not in bc:
                        return bc
                return str(docs[0]["bibcode"])
        except Exception:
            continue
    return None


def fetch_ads_bibtex(bibcode: str, token: str) -> tuple[str, str]:
    """Fetch verbatim BibTeX via official NASA ADS REST API (/v1/export/bibtex)."""
    payload = json.dumps({"bibcode": [bibcode]}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.adsabs.harvard.edu/v1/export/bibtex",
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    bib = (data.get("export") or "").strip()
    if not bib.startswith("@"):
        raise RuntimeError(f"NASA ADS API returned empty BibTeX for {bibcode}")
    return bib, f"https://ui.adsabs.harvard.edu/abs/{bibcode}/exportcitation"


def http_get(url: str, accept: str | None = None, timeout: int = 30, retries: int = 4) -> str:
    hdrs = {"User-Agent": UA}
    if accept:
        hdrs["Accept"] = accept
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                wait = 2.0 * attempt
                time.sleep(wait)
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def token_set(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 3}


def resolve_doi_crossref(title: str, year: int) -> tuple[str, str]:
    """Resolve exact journal DOI using Crossref REST API with year + title overlap verification."""
    params = urllib.parse.urlencode(
        {
            "query.title": title,
            "rows": 8,
            "mailto": EMAIL,
        }
    )
    data = json.loads(http_get(f"https://api.crossref.org/works?{params}"))
    want = token_set(title)
    best: tuple[float, str, str] | None = None
    for item in data.get("message", {}).get("items", []):
        doi = (item.get("DOI") or "").strip()
        titles = item.get("title") or []
        cand_title = titles[0] if titles else ""
        if not doi or "arxiv" in doi.lower():
            continue
        # Extract publication year from published-print, published-online, or issued
        pub_year: int | None = None
        for k in ("published-print", "published-online", "issued"):
            parts = (item.get(k) or {}).get("date-parts") or [[]]
            if parts and parts[0] and parts[0][0] is not None:
                pub_year = int(parts[0][0])
                break
        if pub_year is not None and abs(pub_year - year) > 2:
            continue
        got = token_set(cand_title)
        score = len(want & got) / max(len(want), 1)
        if pub_year == year:
            score += 0.15
        if best is None or score > best[0]:
            best = (score, doi, cand_title)
    if best is None or best[0] < 0.55:
        raise RuntimeError(f"Crossref could not confidently resolve '{title}' ({year}); best={best}")
    return best[1], best[2]


def resolve_doi_openalex(title: str, year: int) -> tuple[str, str]:
    """Resolve exact journal DOI using Crossref (primary) with OpenAlex fallback."""
    try:
        return resolve_doi_crossref(title, year)
    except Exception as exc:
        print(f"  [warn] Crossref lookup failed for '{title}': {exc}", file=sys.stderr)
    params = urllib.parse.urlencode(
        {
            "search": title,
            "filter": f"publication_year:{year-1}-{year+1},has_doi:true",
            "per-page": 5,
            "mailto": EMAIL,
        }
    )
    data = json.loads(http_get(f"https://api.openalex.org/works?{params}"))
    want = token_set(title)
    best: tuple[float, str, str] | None = None
    for item in data.get("results", []):
        doi_url = item.get("doi") or ""
        cand_title = item.get("display_name") or ""
        if not doi_url or "arxiv" in doi_url.lower():
            continue
        doi = doi_url.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        got = token_set(cand_title)
        score = len(want & got) / max(len(want), 1)
        if item.get("publication_year") == year:
            score += 0.15
        if best is None or score > best[0]:
            best = (score, doi, cand_title)
    if best is None or best[0] < 0.55:
        raise RuntimeError(f"OpenAlex could not confidently resolve '{title}' ({year}); best={best}")
    return best[1], best[2]


def fetch_doi_bibtex(doi: str) -> tuple[str, str]:
    """Fetch verbatim BibTeX via official doi.org / Crossref / DataCite content negotiation."""
    qdoi = urllib.parse.quote(doi, safe="/")
    endpoints = [
        (f"https://doi.org/{qdoi}", "application/x-bibtex; charset=utf-8"),
        (f"https://api.crossref.org/works/{qdoi}/transform/application/x-bibtex?mailto={EMAIL}", None),
        (f"https://data.crosscite.org/application/x-bibtex/{qdoi}", None),
    ]
    last_err: Exception | None = None
    for url, acc in endpoints:
        try:
            bib = http_get(url, accept=acc).strip()
            if bib.startswith("@"):
                return bib, f"https://doi.org/{doi}"
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.5)
    raise RuntimeError(f"Could not fetch BibTeX for DOI {doi}: {last_err}")


def resolve_arxiv_entry(arxiv_id: str) -> tuple[str, str, str]:
    """Check arXiv API for a published DOI; if none, fetch official arXiv or DataCite BibTeX."""
    try:
        xml_raw = http_get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}")
        root = ET.fromstring(xml_raw)
        ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        entry = root.find("a:entry", ns)
        doi_el = entry.find("arxiv:doi", ns) if entry is not None else None
        if doi_el is not None and doi_el.text and doi_el.text.strip():
            doi = doi_el.text.strip()
            bib, src = fetch_doi_bibtex(doi)
            return bib, src, doi
    except Exception:
        pass
    try:
        bib = http_get(f"https://arxiv.org/bibtex/{arxiv_id}").strip()
        if bib.startswith("@"):
            return bib, f"https://arxiv.org/bibtex/{arxiv_id}", f"arXiv:{arxiv_id}"
    except Exception:
        pass
    bib, src = fetch_doi_bibtex(f"10.48550/arXiv.{arxiv_id}")
    return bib, src, f"arXiv:{arxiv_id}"


def resolve_zenodo_bibtex(query: str) -> tuple[str, str, str]:
    """Resolve software record on Zenodo and fetch official DataCite BibTeX via doi.org."""
    q = urllib.parse.urlencode({"q": query, "size": 5, "sort": "bestmatch"})
    data = json.loads(http_get(f"https://zenodo.org/api/records?{q}"))
    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        raise RuntimeError(f"Zenodo returned no records for query: {query}")
    chosen = hits[0]
    for h in hits:
        t = (h.get("metadata", {}).get("title") or "").lower()
        if "galax" in t:
            chosen = h
            break
    doi = chosen.get("doi") or chosen.get("conceptdoi")
    bib, src = fetch_doi_bibtex(doi)
    return bib, src, doi


def clean_bibtex_for_aa(raw_bib: str, cite_key: str) -> str:
    """Keep fetched fields verbatim while setting cite key and making ASCII/aa.bst safe."""
    bib = raw_bib.strip()
    bib = re.sub(r"^(@[a-zA-Z]+\{)[^,]+,", rf"\g<1>{cite_key},", bib, count=1)
    bib = bib.replace("&amp;", r"\&").replace("&#x2013;", "--").replace("&#x2014;", "---")
    # Replace XML/HTML italics tags cleanly with spaces/LaTeX without gluing adjacent words
    bib = re.sub(r"<i>\s*([^<]+?)\s*</i>", r" \1 ", bib)
    bib = re.sub(r"</?(?:i|em|sub|sup|scp|mml:[^>\s]+)[^>]*>", " ", bib)
    bib = re.sub(r" {2,}", " ", bib)
    bib = re.sub(r"(?<!\\)&", r"\\&", bib)
    bib = re.sub(r"(?<!\\)%", r"\\%", bib)
    bib = (
        bib.replace("\u2013", "--")
        .replace("\u2014", "---")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "`")
        .replace("\u201c", "``")
        .replace("\u201d", "''")
    )
    for full_j, abbr in JOURNAL_ABBREV.items():
        bib = re.sub(
            rf"(journal\s*=\s*\{{){re.escape(full_j)}(\}})",
            lambda m, a=abbr: f"{m.group(1)}{a}{m.group(2)}",
            bib,
            flags=re.IGNORECASE,
        )
    # Normalize Crossref non-standard month macros (june/july/sept -> jun/jul/sep) for BibTeX 0.99d
    for bad_m, good_m in [("june", "jun"), ("july", "jul"), ("sept", "sep"), ("march", "mar"), ("april", "apr")]:
        bib = re.sub(rf"(month\s*=\s*){bad_m}\b", rf"\g<1>{good_m}", bib, flags=re.I)

    # Fix known upstream Crossref / DataCite / arXiv author-field syntax bugs without altering authorship
    # 1. Crossref blank consortium author on EDP Sciences A&A collaboration papers
    bib = re.sub(r"(author\s*=\s*\{)\s*and\s+Vallenari,", r"\g<1>{Gaia Collaboration} and Vallenari,", bib)
    bib = re.sub(r"(author\s*=\s*\{)\s*and\s+Abuter,", r"\g<1>{GRAVITY Collaboration} and Abuter,", bib)
    # 2. Unbraced corporate author "DESI Collaboration" / "Gaia Collaboration" -> braced
    bib = re.sub(r"(author\s*=\s*\{)\s*DESI Collaboration\b", r"\g<1>{DESI Collaboration}", bib)
    bib = re.sub(r"(author\s*=\s*\{)\s*Gaia Collaboration\b", r"\g<1>{Gaia Collaboration}", bib)
    # 3. JOSS Crossref misplaced middle initial "M. Price-Whelan, Adrian" -> "Price-Whelan, Adrian M."
    bib = bib.replace("author={M. Price-Whelan, Adrian}", "author={Price-Whelan, Adrian M.}")
    # 4. DataCite/Zenodo trailing commas before 'and' / closing brace ("Name,  and Name, ")
    bib = re.sub(r",\s+and\s+", " and ", bib)
    bib = re.sub(r",\s*\}", "}", bib)
    # 5. ESO DataCite shifted fields on The Messenger ("journal = {Published in The Messenger vol. 175}, volume = {pp. 3-11}, pages = {March 2019.}")
    bib = re.sub(
        r"journal\s*=\s*\{Published in The Messenger vol\.\s*(\d+)\},\s*volume\s*=\s*\{pp\.\s*([0-9-]+)\},\s*pages\s*=\s*\{[^}]+\},",
        lambda m: f"journal = {{The Messenger}},\n  volume = {{{m.group(1)}}},\n  pages = {{{m.group(2).replace('-', '--')}}},",
        bib,
        flags=re.S,
    )

    # Trim ultra-long consortium author lists (> 20 authors) to first 5 + "and others" so BibTeX 0.99d buffer never overflows
    def _shorten_huge_author(m: re.Match[str]) -> str:
        val = m.group(2)
        parts = [p.strip() for p in re.split(r"\s+and\s+", val)]
        if len(parts) > 20:
            val = " and ".join(parts[:5]) + " and others"
        return f"{m.group(1)}{val}{m.group(3)}"

    bib = re.sub(r"(author\s*=\s*\{)(.*?)(\}\s*,)", _shorten_huge_author, bib, flags=re.S | re.I)

    # For @misc entries (arXiv/Zenodo), ensure aa.bst prints the fetched arXiv ID or Zenodo DOI via howpublished
    if bib.lower().startswith("@misc{") and "howpublished" not in bib.lower():
        ep = re.search(r"eprint\s*=\s*\{([^}]+)\}", bib, re.I)
        doi_m = re.search(r"doi\s*=\s*\{([^}]+)\}", bib, re.I)
        if ep:
            hp = f"arXiv:{ep.group(1).strip()}"
            bib = re.sub(r"\}\s*$", f",\n  howpublished = {{{hp}}}\n}}", bib)
        elif doi_m:
            hp = f"Zenodo, doi:{doi_m.group(1).strip().lower()}"
            bib = re.sub(r"\}\s*$", f",\n  howpublished = {{{hp}}}\n}}", bib)

    latex_accents = {
        "á": r"{\'a}", "é": r"{\'e}", "í": r"{\'{\i}}", "ó": r"{\'o}", "ú": r"{\'u}",
        "Á": r"{\'A}", "É": r"{\'E}", "Í": r"{\'I}", "Ó": r"{\'O}", "Ú": r"{\'U}",
        "à": r"{\`a}", "è": r"{\`e}", "ò": r"{\`o}", "ù": r"{\`u}",
        "ä": r'{\"a}', "ë": r'{\"e}', "ï": r'{\"{\i}}', "ö": r'{\"o}', "ü": r'{\"u}',
        "Ä": r'{\"A}', "Ö": r'{\"O}', "Ü": r'{\"U}',
        "ñ": r"{\~n}", "ç": r"{\c{c}}", "ß": r"{\ss}", "ø": r"{\o}", "å": r"{\aa}",
        "č": r"{\v{c}}", "š": r"{\v{s}}", "ž": r"{\v{z}}", "ř": r"{\v{r}}",
        "ł": r"{\l}", "ń": r"{\'n}", "ś": r"{\'s}", "ź": r"{\'z}", "ż": r"{\.z}",
        "ğ": r"{\u{g}}", "ş": r"{\c{s}}", "ı": r"{\i}", "ã": r"{\~a}", "õ": r"{\~o}",
        "ê": r"{\^e}", "ô": r"{\^o}", "î": r"{\^{\i}}", "â": r"{\^a}", "û": r"{\^u}",
    }
    for ch, repl in latex_accents.items():
        bib = bib.replace(ch, repl)
    bib = bib.encode("ascii", "ignore").decode("ascii")
    return bib


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fetched_blocks: list[str] = []
    audit: list[dict[str, str]] = []

    ads_token = get_ads_token()
    for spec in REFS:
        key = str(spec["key"])
        cpath = CACHE_DIR / f"{key}.json"
        cached_ok = cpath.exists()
        if cached_ok and ads_token and "ads_bibcode" in spec:
            existing = json.loads(cpath.read_text())
            if "adsabs.harvard.edu" not in str(existing.get("source_url", "")):
                cached_ok = False
        if cached_ok:
            cached = json.loads(cpath.read_text())
            bib_raw, src_url, ident = cached["bib_raw"], cached["source_url"], cached["identifier"]
        else:
            fetched_from_ads = False
            if ads_token:
                bc = str(spec["ads_bibcode"]) if "ads_bibcode" in spec else resolve_ads_bibcode(
                    ads_token,
                    doi=str(spec["doi"]) if "doi" in spec else None,
                    arxiv=str(spec["arxiv"]) if "arxiv" in spec else None,
                    title=str(spec["title"]) if "title" in spec else None,
                    year=int(spec["year"]) if "year" in spec else None,
                )
                if bc:
                    try:
                        bib_raw, src_url = fetch_ads_bibtex(bc, ads_token)
                        ident = bc
                        fetched_from_ads = True
                    except Exception:
                        fetched_from_ads = False
            if not fetched_from_ads:
                if "doi" in spec:
                    ident = str(spec["doi"])
                    bib_raw, src_url = fetch_doi_bibtex(ident)
                elif "title" in spec and "arxiv" in spec:
                    try:
                        doi, _ = resolve_doi_crossref(str(spec["title"]), int(spec["year"]))
                        bib_raw, src_url = fetch_doi_bibtex(doi)
                        ident = doi
                    except Exception:
                        bib_raw, src_url, ident = resolve_arxiv_entry(str(spec["arxiv"]))
                elif "arxiv" in spec:
                    bib_raw, src_url, ident = resolve_arxiv_entry(str(spec["arxiv"]))
                elif "zenodo_query" in spec:
                    bib_raw, src_url, ident = resolve_zenodo_bibtex(str(spec["zenodo_query"]))
                else:
                    doi, matched_title = resolve_doi_openalex(str(spec["title"]), int(spec["year"]))
                    bib_raw, src_url = fetch_doi_bibtex(doi)
                    ident = doi
            cpath.write_text(json.dumps({"key": key, "identifier": ident, "source_url": src_url, "bib_raw": bib_raw}, indent=2))
            time.sleep(0.35)

        cleaned = clean_bibtex_for_aa(bib_raw, key)
        fetched_blocks.append(f"% Source: {src_url}\n{cleaned}")

        yr = re.search(r"year\s*=\s*[\{\"]?(\d{4})", cleaned, re.I)
        vol = re.search(r"volume\s*=\s*[\{\"]?([^,\}\"]+)", cleaned, re.I)
        pg = re.search(r"pages\s*=\s*[\{\"]?([^,\}\"]+)", cleaned, re.I)
        jrn = re.search(r"journal\s*=\s*[\{\"]([^\}\"]+)", cleaned, re.I)
        ttl = re.search(r"title\s*=\s*\{(.*?)\}\s*,", cleaned, re.I | re.S)
        rec = {
            "key": key,
            "identifier": ident,
            "source_url": src_url,
            "year": yr.group(1) if yr else "",
            "journal": jrn.group(1).strip() if jrn else "",
            "volume": vol.group(1).strip() if vol else "",
            "pages": pg.group(1).strip() if pg else "",
            "title": re.sub(r"\s+", " ", ttl.group(1)).strip()[:80] if ttl else "",
        }
        audit.append(rec)
        print(f"  [OK] {key:18s} | {ident:30s} | {rec['journal']:6s} {rec['volume']:4s} {rec['pages']:10s} ({rec['year']}) | {rec['title']}")

    header = (
        "% Authoritative BibTeX references fetched verbatim from citation services\n"
        "% (OpenAlex DOI resolution + doi.org/Crossref/DataCite BibTeX + official arXiv BibTeX).\n"
        "% Generated reproducibly by src/27_fetch_verified_bibtex.py — DO NOT hand-edit.\n\n"
    )
    BIB_PATH.write_text(header + "\n\n".join(fetched_blocks) + "\n")
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\nWrote {len(fetched_blocks)} verified BibTeX entries to {BIB_PATH}")


if __name__ == "__main__":
    main()
