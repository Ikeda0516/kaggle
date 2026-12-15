"""12-14: what the Submissions page shows for our last submissions (title, file name, description, version URL)."""
from kaggle.api.kaggle_api_extended import KaggleApi
a = KaggleApi(); a.authenticate()
for s in a.competition_submissions("enveda-CASMI26-molecule-id-mass-spectra", page_size=8):
    if s.ref in (59779401, 59828241, 59770821, 59758234, 59733506):
        print(s.ref, s.date, "|", s.file_name, "|", s.public_score, "|", s.description, "|", getattr(s, "url", ""), "|", getattr(s, "title", ""))
