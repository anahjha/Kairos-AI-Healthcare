import requests
import xml.etree.ElementTree as ET

# Search PubMed
query = "fatigue dizziness weight loss"

search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

search_params = {
    "db": "pubmed",
    "term": query,
    "retmode": "json",
    "retmax": 5
}

search_response = requests.get(search_url, params=search_params)
search_data = search_response.json()

pmids = search_data["esearchresult"]["idlist"]

print("PubMed search successful!")
print("PMIDs found:", pmids)

# Retrieve the actual papers
fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

fetch_params = {
    "db": "pubmed",
    "id": ",".join(pmids),
    "retmode": "xml"
}

fetch_response = requests.get(fetch_url, params=fetch_params)

root = ET.fromstring(fetch_response.text)

print("\n--- PUBMED ARTICLES ---\n")

for article in root.findall(".//PubmedArticle"):

    pmid = article.findtext(".//PMID")
    title = article.findtext(".//ArticleTitle")

    abstract_parts = article.findall(".//AbstractText")
    abstract = " ".join(
        part.text for part in abstract_parts
        if part.text
    )

    print("PMID:", pmid)
    print("TITLE:", title)
    print("ABSTRACT:", abstract[:1000])
    print("-" * 80)