import requests
import xml.etree.ElementTree as ET


PUBMED_SEARCH_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
)

PUBMED_FETCH_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
)


def search_pubmed(query, max_results=20):
    """
    Search PubMed and return article information.
    """

    print(f"PubMed query: {query}")

    # ========================================================
    # 1. SEARCH PUBMED
    # ========================================================

    search_params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": max_results
    }

    try:

        response = requests.get(
            PUBMED_SEARCH_URL,
            params=search_params,
            timeout=60
        )

        response.raise_for_status()

        search_data = response.json()

    except requests.exceptions.RequestException as e:

        print(f"PubMed search failed: {e}")
        return []

    pmids = search_data["esearchresult"]["idlist"]

    if not pmids:
        return []

    print(f"Found {len(pmids)} PubMed article(s).")

    # ========================================================
    # 2. FETCH ARTICLE DETAILS
    # ========================================================

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml"
    }

    try:

        fetch_response = requests.get(
            PUBMED_FETCH_URL,
            params=fetch_params,
            timeout=120
        )

        fetch_response.raise_for_status()

    except requests.exceptions.RequestException as e:

        print(f"PubMed article retrieval failed: {e}")
        return []

    # ========================================================
    # 3. PARSE XML
    # ========================================================

    try:

        root = ET.fromstring(
            fetch_response.text
        )

    except ET.ParseError:

        print("Could not parse PubMed response.")
        return []

    papers = []

    # ========================================================
    # 4. EXTRACT ARTICLES
    # ========================================================

    for article in root.findall(
        ".//PubmedArticle"
    ):

        pmid = article.findtext(
            ".//PMID"
        )

        title = article.findtext(
            ".//ArticleTitle"
        )

        abstract_parts = article.findall(
            ".//AbstractText"
        )

        abstract = " ".join(
            part.text.strip()
            for part in abstract_parts
            if part.text
        )

        if title and abstract:

            papers.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract
                }
            )

    return papers