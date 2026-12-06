# Publishing MinBit to PyPI & Homebrew

MinBit's GitHub Actions workflows automate wheel building, testing, and release packaging across macOS, Linux, and Windows.

---

## 1. Publishing to PyPI (`pip install minbit`) — Zero-Token OIDC Setup

`.github/workflows/pypi.yml` builds and tests **6 distributions** on every tag (`v*`):
- Source distribution: `minbit-<ver>.tar.gz`
- macOS wheels: `py3-none-macosx_11_0_arm64.whl`, `py3-none-macosx_10_15_x86_64.whl`
- Linux wheels: `py3-none-manylinux_2_28_x86_64.whl`, `py3-none-manylinux_2_28_aarch64.whl` (statically linked `libstdc++`/`libgcc`)
- Windows wheel: `py3-none-win_amd64.whl` (self-contained `/MT` DLL, no VCRedist needed)

### One-Time Setup on PyPI (30 seconds)
1. Log in to **https://pypi.org/manage/account/publishing/** (create a PyPI account with 2FA if needed).
2. Under **Add a new pending publisher**, fill in:
   - **PyPI Project Name**: `minbit`
   - **Owner**: `NeiH4207`
   - **Repository name**: `minbit`
   - **Workflow name**: `pypi.yml`
   - **Environment name**: `pypi`
3. In your GitHub repository (`Settings -> Variables -> Actions`), add a repository variable:
   - `ENABLE_PYPI_PUBLISH` = `true`
4. To publish an existing release immediately, open **Actions -> Build & Publish PyPI Wheels -> Run workflow** and select `publish_to_pypi = true` (or push a new tag `v*`).

*(Manual fallback with `twine`: download the built artifacts from the `Build & Publish PyPI Wheels` workflow run and run `twine upload dist/*`.)*

---

## 2. Homebrew Installation & Tap Maintenance

### Direct Install (Works Immediately from `NeiH4207/minbit`)
```bash
brew tap NeiH4207/minbit https://github.com/NeiH4207/minbit.git
brew install NeiH4207/minbit/minbit
```

### Updating `Formula/minbit.rb` After a New Tag
After pushing tag `vX.Y.Z`, run:
```bash
python3 packaging/update_homebrew_formula.py --tag vX.Y.Z
git add Formula/minbit.rb
git commit -m "chore(homebrew): update Formula/minbit.rb to vX.Y.Z"
git push origin main
```

### Optional Dedicated Tap (`brew install NeiH4207/tap/minbit`)
If you prefer the shorter `NeiH4207/tap/minbit` syntax, create a public GitHub repo named `NeiH4207/homebrew-tap` and copy `Formula/minbit.rb` into `Formula/minbit.rb` in that repo.
