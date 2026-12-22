# Maintaining the public series

The public repository starts at v1.0.0. Earlier internal 2.x experiments are historical records. Keep the public repository separate from the research history. Push only the clean snapshot. Keep private captures, credentials, machine paths, proprietary datasets and model files out of the index. The public source checker compares archives with tracked files.

## Continuous development

Use short-lived branches and reviewed pull requests into main. Require the package and full regression workflows before merging. Use synthetic fixtures in CI. For live changes record the backend, actual work, clean replay, failure cases and whether attribution was established. Put user-facing changes in CHANGELOG.md. Avoid breaking the exported Python API or evidence schema within v1. Increment the major version or provide a compatibility reader for incompatible changes.

## Check the developer docs

With the current checkout installed in a clean Python 3.12 environment, run `python tools/api_index.py --check`. After an intentional API change regenerate with `python tools/api_index.py`. Keep the [guide](DEVELOPER_GUIDE.md), [API contracts](API.md), [assistant context](../llms.txt) and [integration example](../examples/generative/custom_evolve.py) aligned. Run `python -m pytest -q tests/test_developer_docs.py` and exercise the model examples from a directory outside the checkout.

## Publishing updates

1. The public distribution is [origami-local](https://pypi.org/project/origami-local/), imported as `origami`. Keep the [install guide](START.md), README, project links and `PYPI.md` aligned. PyPI displays the metadata bundled in a release. A GitHub documentation change alone leaves the current PyPI listing unchanged.
2. The trusted publisher uses `severian42/ORIGAMI-AI`, workflow `release.yml` and environment `pypi`. Keep deployments restricted to **tags** matching `v*`. Confirm the matching tag exists on GitHub before dispatching the release workflow. See [PyPI publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
3. Update project metadata, `origami.__version__`, changelog and installation examples together. Run the [acceptance checks](RELEASE.md). On a release commit, create the matching vX.Y.Z tag. Run the **Release to PyPI** workflow with publishing left off. Inspect the generated wheel and source archive.
4. To publish, dispatch that workflow on the verified tag with **publish** selected. Only the separate publishing job receives an identity token. It downloads the distributions and runs the PyPA action. Do not put project code, tests or package installation in that job. It rebuilds in the build job for each dispatch. Review the artifact for that run before approving the environment. No static registry token belongs in the repository.
5. After successful publication, install the exact index version in a new environment, run the smoke tests and record the hashes and release notes. For a bad build, stop further releases, document impact, yank where appropriate and ship a new version. Never overwrite or reuse an existing version.

Reference workflow guidance is available from [PyPA](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/).
