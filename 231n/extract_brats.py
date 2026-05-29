import modal

app = modal.App("extract-brats")
vol = modal.Volume.from_name("brats2021")

@app.function(volumes={"/data": vol}, timeout=3600)
def extract():
    import subprocess
    subprocess.run([
        "tar", "-xf", "/data/BraTS2021_Training_Data.tar", "-C", "/data/"
    ], check=True)
    vol.commit()
    print("Done!")

@app.local_entrypoint()
def main():
    extract.remote()