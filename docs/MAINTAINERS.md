# Maintaining the public series

The public repository starts at v1.0.0. Earlier internal 2.x experiments are historical records. Keep the public repository separate from the research history. Push only the clean snapshot. Keep private captures, credentials, machine paths, proprietary datasets and model files out of the index. The public source checker compares archives with tracked files.

## Continuous development

Use short-lived branches and reviewed pull requests into main. Require the package and full regression workflows before merging. Use synthetic fixtures in CI. For live changes record the backend, actual work, clean replay, failure cases and whether attribution was established. Put user-facing changes in CHANGELOG.md. Avoid breaking the exported Python API or evidence schema within v1. Increment the major version or provide a compatibility reader for incompatible changes.

## First publication

1. Choose the public GitHub owner and repository. Configure branch protection and protected version tags. Verify package identity, license, notices and availability of origami-local on the package index. The repository does not claim an index name.
2. Create the GitHub environment **pypi** with release reviewers and deployment restricted to version tags. Configure a PyPI trusted publisher using the real owner, repository, workflow filename **release.yml** and environment **pypi**. A first publication can use a pending publisher. See [PyPI setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) and [publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
3. Update project metadata, origami.__version__, changelog and installation examples together. Run the [acceptance checks](RELEASE.md). On a release commit, create the matching vX.Y.Z tag. Run the **Release to PyPI** workflow with publishing left off. Inspect the generated wheel and source archive.
4. To publish, dispatch that workflow on the verified tag with **publish** selected. Only the separate publishing job receives an identity token. It downloads the distributions and runs the PyPA action. Do not put project code, tests or package installation in that job. It rebuilds in the build job for each dispatch. Review the artifact for that run before approving the environment. No static registry token belongs in the repository.
5. After successful publication, install the exact index version in a new environment, run the smoke tests and record the hashes and release notes. For a bad build, stop further releases, document impact, yank where appropriate and ship a new version. Never overwrite or reuse an existing version.

Reference workflow guidance is available from [PyPA](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/).
