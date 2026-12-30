# Submit the project on GitHub

## Use the browser upload package

1. Download `Ahmadullah_Gun_Detection_GitHub_Web_Upload.zip` and extract it into a new location. Open its `gun-detection-deep-learning` folder. Use this new folder for the upload.
2. Leave any files ending in `.gz` as they are. These contain the original large prediction files and one training log, stored with lossless compression. The final metrics, report, plots, and code remain in their normal formats.
3. Open the **Code** page of your existing GitHub repository. There is no need to delete or recreate the repository after a failed upload. Check which files, if any, are already present.
4. Start a fresh upload with **Add file → Upload files**. If the repository is still empty, click **uploading an existing file** instead.

## Upload in two batches

Always start each batch from the repository's main **Code** page so folders are placed at the correct level. In the Ubuntu file manager, **Ctrl+H** shows `.gitignore`.

| Batch | Items to drag into the GitHub upload page |
| --- | --- |
| 1 | Everything inside `gun-detection-deep-learning` **except** the `results` folder: root files, `.gitignore`, `scripts`, `docs`, `assets`, `data`, and `runs` |
| 2 | The entire `results` folder |

For batch 1, select all items with **Ctrl+A**, then hold **Ctrl** and click `results` once to deselect only that folder. Drag the selected files and folders into GitHub. Upload the contents inside the project folder so `README.md` appears at the repository's top level.

Wait until the files have uploaded. Enter a commit message, such as `Add project code and report`, and click **Commit changes**. If GitHub offers a branch choice for your own new repository, commit to its default branch. Confirm the committed files are visible on the **Code** page.

Then start a new upload from that main page, drag in the `results` folder, and commit with a message such as `Add final evaluation evidence`.

GitHub documents a limit of **25 MiB per file** and **100 files per browser upload**. Every file in this package is below 6 MB, and the entire package contains fewer than 100 files. These size checks do not guarantee that a browser or connection will complete an upload. Source: [GitHub file-upload documentation](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository).

## Check and submit

Open the repository's main page and check that:

- The README appears below the file list.
- `docs/report.md` displays the report.
- `docs/final_report.pdf` is available.
- `scripts` contains the source code.
- `results/COCO_Standard_Test_20261216_110516/all_metrics.csv` contains the final scores.

Copy the repository URL. In the teacher's **Project Upload** assignment, use **Your work → Add or create → Link** to add it. Attach the report PDF with **Add or create → File**. Click **Turn in**, confirm, and check that the assignment says **Turned in**. The GitHub upload alone does not submit the classroom assignment. Source: [Google Classroom submission instructions](https://support.google.com/edu/classroom/answer/6020285?hl=en&co=GENIE.Platform%3DDesktop).

The teacher's message requests a soft copy and says a GitHub link is appreciated if possible. If GitHub is still blocking the upload, attach the project ZIP and PDF directly to the assignment and submit those before the deadline.

## Suggested repository description

> Academic comparison of YOLO11n, Faster R-CNN, and SSDLite320 for gun detection, including the final report, research code, and reproducible saved-prediction evaluation.

## Suggested assignment submission text

> Dear Dr. Abdul Malik,  
> I am submitting my project, **Gun Detection Using Deep Learning**. The attached files contain my report, source code, and final evaluation results. The GitHub repository also provides the report in Markdown and instructions for checking the saved metrics.  
> Repository: paste your actual GitHub URL here.  
> Prepared by: Ahmadullah.

If submitting the ZIP without GitHub, remove the GitHub sentence and repository line from this message.

The package is prepared locally. Uploading it to GitHub and turning in the assignment are separate steps that must still be completed.
