"""Local interface for the batch commands."""
import csv
import subprocess
import sys
from pathlib import Path

import streamlit as st
from mitevision import MODELS, ROOT, WEIGHTS

st.set_page_config(page_title='miteVision', layout='wide')
st.title('miteVision')
st.caption('Two-spotted spider mite counts and leaf damage • Local folders')
mode = st.radio('Analysis', ['detect', 'damage', 'analyze'], horizontal=True,
                format_func={'detect':'Count mites','damage':'Map damage','analyze':'Run both'}.get)
source = st.text_input('Image folder', 'test/images')
output = st.text_input('New output folder', 'results/' + mode + '-run')
cmd = [sys.executable, str(ROOT/'mitevision.py'), mode, '--input', source, '--output', output]
if mode != 'damage':
    model = st.selectbox('Detector', ['v210','v209','v211'])
    st.caption('Install weights first with python download_models.py --model ' + model)
    cmd += ['--model',model,'--confidence',str(st.slider('Detection confidence',0.,1.,.5))]
if mode != 'detect':
    st.info('Positive patch percentage is not the percentage of leaf area damaged. Unmasked runs include background.')
    st.caption('Install VGG16 with `python download_models.py --model vgg16` (1.6 GB).')
    checkpoint = st.text_input('VGG16 checkpoint', str(WEIGHTS))
    masks = st.text_input('Optional mask folder (image.jpg.png)')
    cmd += ['--checkpoint',checkpoint,'--threshold',str(st.slider('Positive patch threshold',0.,1.,.5))]
    if masks:
        cmd += ['--masks',masks]
if st.button('Run analysis', type='primary'):
    st.session_state.pop('report',None)
    with st.spinner('Processing images…'):
        result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        st.error('Analysis reported errors. Check the log and any available status columns.')
        st.code((result.stdout + result.stderr)[-2500:])
    report = Path(output)/'summary.csv'
    if report.is_file() and str(report) in result.stdout.splitlines():
        st.session_state.report = report
if 'report' in st.session_state:
    report = st.session_state.report
    st.subheader(f'Last run · {report}')
    with report.open() as f:
        rows = list(csv.DictReader(f))
    st.dataframe(rows)
    st.download_button('Download CSV',report.read_bytes(),'summary.csv','text/csv')
    row = st.selectbox('Preview',rows,format_func=lambda r:r['Image_relative_path'])
    for col,key,label in zip(st.columns(2),['Output_image','Damage_map'],['Detections','Damage score · green low, red high']):
        if row.get(key):
            col.image(row[key],caption=label)
