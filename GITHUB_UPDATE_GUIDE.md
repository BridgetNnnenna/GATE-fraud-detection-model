# Safely update the existing GATE GitHub repository to Version 2.0

Repository: https://github.com/BridgetNnnenna/GATE-fraud-detection-model

**Important:** Do not delete your repository, delete V1 source code, force-push, or upload the ZIP itself as the only repository content. Your current public README has outdated or overconfident wording. This update replaces the README while preserving the V1 implementation in source control.

## Best method — GitHub Desktop (Windows, no terminal required)

1. On GitHub, open your repository and choose **Code > Open with GitHub Desktop** (install GitHub Desktop if necessary). Clone your repository to a local folder.
2. **Create a backup:** on the GitHub site choose **Code > Download ZIP**. Optionally create a tag `v1.0-original` from the current commit before making changes.
3. In the cloned repository folder, copy **the CONTENTS of this package's `GATE_V2_GitHub_Complete_Repository` folder** into it. Choose **Replace** for `README.md` and `.gitignore` when prompted. Keep the `.git` folder in the cloned repository untouched. The old scripts and outputs stay in place; this package adds `v2/`, new docs and version-history files.
4. Open GitHub Desktop and review the **Changes** tab. Verify the main README states that V2 is retrospective exploratory research and that original `src/` remains intact. Do not commit accidental secrets, private data, or very large datasets.
5. Commit with message: `Document GATE Version 2.0 reassessment and preserve V1 research history`.
6. Choose **Push origin**. Confirm the public README and manuscript link load correctly.
7. On GitHub, open **Releases > Draft a new release**. Create tag `v2.0-research`, title **GATE Version 2.0 — Exploratory Research Reassessment**, paste the text from `RELEASE_NOTES_v2.0.md`, and publish. Publish a release only after checking accuracy and privacy.
8. Edit the repository **About** description (gear icon). Suggested text: `Explainable financial-crime screening research | GATE V2 retrospective Elliptic/Elliptic2 evaluation, transparent graph ablations, and reproducibility limitations.` Update topics to `financial-crime`, `aml`, `explainable-ai`, `machine-learning`, `elliptic`, `research` as relevant.

## Alternative — Git command line

From a parent directory, with Git installed:

```bash
git clone https://github.com/BridgetNnnenna/GATE-fraud-detection-model.git
cd GATE-fraud-detection-model
git tag v1.0-original
# Copy the CONTENTS of this package folder into this cloned repository.
git status
git add README.md .gitignore CHANGELOG.md CITATION.cff GITHUB_UPDATE_GUIDE.md RELEASE_NOTES_v2.0.md docs v2 legacy
git commit -m "Document GATE Version 2.0 reassessment and preserve V1 research history"
git push origin main
git push origin v1.0-original
```

Now create the GitHub release using `v2.0-research` as the tag after confirming the main branch has been pushed.

If the main branch or tag is protected or a tag exists already, do not force the update. Use a new branch / pull request and choose a distinct tag.

## Web browser alternative

On the repository page select **Add file > Upload files** and upload selected files and folders from the extracted package. Replace `README.md` using the file edit pencil if upload does not correctly replace it; upload the `v2/` and `docs/` folders retaining their paths. Commit changes. Browser upload limit is **25 MiB per file**, and the UI may have bulk-file limitations. GitHub Desktop is preferable for multi-folder changes.

## Quality control after upload

- [ ] Homepage heading identifies Version 2.0 and shows no “proven real-time fraud detection” claim.
- [ ] Repository About description updated separately.
- [ ] `docs/GATE_Version_2_0_Manuscript_2026-11-12.pdf` opens.
- [ ] Original V1 `src/` scripts and archived `results/` remain.
- [ ] `v2/source_provenance.json` is present.
- [ ] V2 code is clearly labeled experimental/not turnkey.
- [ ] No bank customer information, emails, CVs, recommendation letters, credentials or unlicensed datasets present.
- [ ] Release `v2.0-research` is published with candid caveats.
- [ ] GitHub URL and release URL can be sent to reviewers and referenced in the NIW exhibits.

**Do not replace the working paper with the NIW petition or reviewer emails.** They are private administrative evidence, not part of this scientific repository.
