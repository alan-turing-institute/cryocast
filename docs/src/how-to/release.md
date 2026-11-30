# Create a release

CryoCast uses [CalVer](https://calver.org/) version numbers with the format `YYYY.MM`, for example `2026.10`.
Make a release at least once for each milestone.
Make a release sooner if there are important changes or improvements to the model.

## 1. Prepare the release

1. Create a branch for the release.
2. Change the `version` in `pyproject.toml` to the new version. Change all other metadata that is different for the new release.
3. Open a pull request and merge it into `main`.

## 2. Publish the release on GitHub

1. On the main repository page, go to **Releases** > **Draft a new release**.
2. Click **Choose a tag** and create a tag with the name of the version.
3. Select the commit that you merged into `main` as the target of the release.
4. Complete the descriptive fields and publish the release.

## 3. Run the model comparison suite

Train the default set of models on HPC with the tagged release.
Use the full dataset and all the other defaults.
Do one run for the northern hemisphere and one run for the southern hemisphere.
Train these models:

- the persistence baseline, or a similar climatology baseline
- the models that have the best performance at the time of the release

For each run, set the W&B run name to the version and the model type, for example `2026-10-persistence`.
Set the name in your local config, or at the command line:

```yaml
reporting:
  loggers:
    wandb:
      name: <name>
```

The baseline configs are tuned to complete in one of these ways:

- single-stage training in one 24-hour GPU job on JASMIN
- multistage training in two linked 24-hour GPU jobs on JASMIN

## 4. Evaluate and archive the models

1. Evaluate each trained model. Give the evaluation run the same version-based name.
2. Attach the summary evaluation plots and metrics to the GitHub release.
3. Copy the folders of the trained and evaluated runs to SharePoint as a backup.
