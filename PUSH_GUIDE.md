# Push guide (GitHub, Windows PowerShell)

The repository already has its git history; you only need to create the remote and push.

1. **Unzip** `cad-part-inspector.zip` somewhere, e.g. `C:\work\cad-part-inspector`, and open PowerShell there:
   ```powershell
   cd C:\work\cad-part-inspector
   git log --oneline
   ```
   You should see the commits. If `git log` says "not a git repository", you unzipped the folder
   without its hidden `.git` folder: re-extract with a tool that keeps hidden files (Windows
   Explorer's "Extract All" does).

2. **Check that your identity is on the commits** (`git log --format="%an <%ae>" -1`). If not:
   ```powershell
   git config user.name "CH. A S V Raghavendra Rao"
   git config user.email "<your GitHub email>"
   ```

3. **Create an empty repository on GitHub**: github.com → New repository → name
   `cad-part-inspector` → *Public* or *Private* → **do not** add a README, .gitignore or licence
   (the repo already has them).

4. **Add the remote and push**:
   ```powershell
   git remote add origin https://github.com/Raghava00001/cad-part-inspector.git
   git push -u origin main
   ```
   The first push uploads about 55 MB (sample photos, masks and result images), so it can take a
   minute or two. The largest file is `data/main/Mask_00_00.bmp` at 48.8 MB, under GitHub's 100 MB
   limit, so no Git LFS is needed.

5. **Verify on GitHub:** the README renders with the results table and the report images. Open
   `results/main/BG_00_TestImage_report.png` in the browser.

6. **Optional, a fresh-clone check** (the same check done before hand-over):
   ```powershell
   cd $env:TEMP
   git clone https://github.com/Raghava00001/cad-part-inspector.git cpi-check
   cd cpi-check
   python -m venv .venv
   .\.venv\Scripts\python -m pip install -r requirements-dev.txt
   .\.venv\Scripts\python -m pytest
   .\.venv\Scripts\python main.py --all data
   ```

7. **Submit:** upload the screenshots listed in `SUBMISSION.md` to the Google Form, and put the
   GitHub link in it if the form has a field for one.
