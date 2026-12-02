# -*- coding: utf-8 -*-
"""The 13-study / 23-row extraction dataset reported in Table 1 of the article
(Siddalingaiah HS, Indian J Fam Med, doi:10.25259/IJFM_34_2026).
Writes r5_extracted_studies.csv when run directly."""
import pandas as pd

# study_id, first_author, year, state, n, setting, design, delay_type,
# central_value, central_metric, dispersion_value, dispersion_type, provenance
ROWS = [
    # patient (k=6)
    ("IJCMPH2020","Prabhunatti S",2020,"Karnataka",66,"Tertiary (smear+ pulmonary)","Cross-sectional","patient",13.13,"mean",None,None,"full_text"),
    ("IJPH2022_BAL","Balasubramanian A",2022,"Tamil Nadu",313,"Public TB unit","Cross-sectional","patient",25.0,"median",None,None,"full_text"),
    ("DRTB2023_SHAH","Sheth M",2023,"Gujarat",93,"DR-TB pathway (Vadodara)","Cross-sectional","patient",12.0,"median",22.5,"IQR","abstract"),
    ("PMID38948543","Ahmad Z",2024,"Uttar Pradesh",2053,"Tertiary care","Cross-sectional","patient",31.77,"mean",None,None,"full_text"),
    ("TM2025","Sinha S",2025,"Odisha",433,"EPTB tertiary","Prospective cohort","patient",29.4,"median",None,None,"full_text"),
    ("PLOSONE2026","Veerabhadra Swamy GS",2026,"Karnataka",204,"Tertiary chest hospital","Cross-sectional","patient",30.0,"median",25.0,"IQR","full_text"),
    # diagnostic (k=5)
    ("IJCMPH2020","Prabhunatti S",2020,"Karnataka",66,"Tertiary (smear+ pulmonary)","Cross-sectional","diagnostic",25.3,"mean",None,None,"full_text"),
    ("IJPH2022_BAL","Balasubramanian A",2022,"Tamil Nadu",313,"Public TB unit","Cross-sectional","diagnostic",22.0,"median",None,None,"full_text"),
    ("PMID38948543","Ahmad Z",2024,"Uttar Pradesh",2053,"Tertiary care","Cross-sectional","diagnostic",5.82,"mean",None,None,"full_text"),
    ("TM2025","Sinha S",2025,"Odisha",433,"EPTB tertiary","Prospective cohort","diagnostic",28.0,"median",None,None,"full_text"),
    ("PLOSONE2026","Veerabhadra Swamy GS",2026,"Karnataka",204,"Tertiary chest hospital","Cross-sectional","diagnostic",12.0,"median",16.0,"IQR","full_text"),
    # treatment (k=2)
    ("IJPH2022_BAL","Balasubramanian A",2022,"Tamil Nadu",313,"Public TB unit","Cross-sectional","treatment",1.0,"median",None,None,"full_text"),
    ("DEL2023_KUM","Kumawat A",2023,"Delhi",280,"Public TB unit (smear+ PTB)","Prospective cohort","treatment",15.0,"median",None,None,"abstract"),
    # total (k=10)
    ("IJTB2022_CHA","Chadha VK",2022,"Karnataka",228,"Urban TB unit (Bengaluru)","Cross-sectional","total",44.0,"median",None,None,"abstract"),
    ("IJTB2022_CHA","Chadha VK",2022,"Karnataka",228,"Urban TB unit (Bengaluru)","Cross-sectional","total",68.0,"mean",None,None,"abstract"),
    ("PMID37459028","Giridharan P",2023,"Tamil Nadu",68,"Tertiary paediatric (CNS-TB)","Retrospective cohort","total",44.0,"mean",64.1,"SD","abstract"),
    ("PMID38948543","Ahmad Z",2024,"Uttar Pradesh",2053,"Tertiary care","Cross-sectional","total",36.33,"mean",None,None,"full_text"),
    ("PMID39775521","Hassan S",2024,"Madhya Pradesh",180,"Rural Ujjain EPTB cohort","Cross-sectional","total",35.0,"median",None,None,"abstract"),
    ("PMID37198982","Supehia S",2024,"Uttarakhand",216,"Public hospital","Cross-sectional","total",81.0,"median",None,None,"abstract"),
    ("PMID41045529","Malik TZ",2025,"Delhi",439,"Public TB unit","Cross-sectional","total",49.5,"mean",None,None,"abstract"),
    ("TM2025","Sinha S",2025,"Odisha",433,"EPTB tertiary","Prospective cohort","total",70.7,"median",None,None,"full_text"),
    ("PHA2026","Shewade HD",2026,"Multi-state",1080,"National programme","Cohort (ACF vs PCF)","total",46.0,"median",None,None,"full_text"),
    ("PLOSONE2026","Veerabhadra Swamy GS",2026,"Karnataka",204,"Tertiary chest hospital","Cross-sectional","total",43.0,"median",32.0,"IQR","full_text"),
]
COLS = ["study_id","first_author","year","state","n","setting","design","delay_type",
        "central_value","central_metric","dispersion_value","dispersion_type","provenance"]

# The "year" column above is the year coded in the analysis (it enters the PCA as a feature)
# and is kept exactly as used for the published results. Hassan S (PLoS One 2025;20:e0316273)
# was coded 2024; its publication year is 2025, which is what the article and the figure labels
# show. Figure labels use LABEL_YEAR; the analysis is unchanged.
LABEL_YEAR = {"PMID39775521": 2025}

def load():
    return pd.DataFrame(ROWS, columns=COLS)

if __name__ == "__main__":
    df = load()
    df.to_csv("r5_extracted_studies.csv", index=False)
    print("rows:", len(df), "| unique studies:", df.study_id.nunique())
    print(df.groupby("delay_type").size())
