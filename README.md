# spectrum-fitting
🛠️ Installation Guide

Ensure Python (3.8+) is installed on your computer.

Download code: Save Raman fitting tools.py to a local folder.

Install dependencies: Run the following command in Terminal (or CMD) to install all required libraries at once:

pip install streamlit pandas numpy scipy scikit-learn plotly openpyxl kaleido

Note: openpyxl is used for Excel file reading, kaleido for image export.

🚀 Usage

Launch the program: Run in terminal:

streamlit run “Raman fitting tools.py” Data import:

Upload data files via the left sidebar.

Data format requirements:

Column 1: Wavenumber (Raman Shift).

Column 2: Intensity (Counts).

The program defaults to analyzing the first two columns. Parameter Settings (Sidebar):

Preprocessing: Adjust Min/Max Wavenumber to select the region of interest.

Fitting Strategy: Choose 2-Peak Model or 3-Peak Model. View Results & Export:

The main interface automatically displays fitting results (solid lines) and peak separations (shaded regions).

The bottom sidebar shows R² and detailed peak parameters (position, area).

Click the camera icon in the top-right corner of the chart to download an SVG image.

Click the “Download Parameters (CSV)” button at the bottom to save the data results.
