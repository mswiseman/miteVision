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
    st.info('Use a leaf mask to estimate the percentage of leaf area flagged for damage.')
    st.caption('Install VGG16 with `python download_models.py --model vgg16` (1.6 GB).')
    checkpoint = st.text_input('VGG16 checkpoint', str(WEIGHTS))
    mask_mode = st.selectbox('Leaf mask', ['Unmasked', 'Automatic (Blackbird)', 'Mask folder'])
    cmd += ['--checkpoint',checkpoint,'--threshold',str(st.slider('Damage score threshold',0.,1.,.5))]
    if mask_mode == 'Mask folder':
        masks = st.text_input('Mask folder (image.jpg.png)')
        minimum = st.slider('Minimum leaf fraction per patch', 0., 1., 0., .05,
                            help='Use 0 to score every patch that touches the leaf and cover the full mask.')
        cmd += ['--masks',masks,'--min-leaf',str(minimum)]
    elif mask_mode == 'Automatic (Blackbird)':
        cmd.append('--auto-mask')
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
    previews = [(key, label) for key, label in [
        ('Output_image', 'Detections'), ('Damage_map', 'Damage score · green low, red high'),
        ('Leaf_mask', 'Automatic leaf mask')] if row.get(key)]
    if previews:
        for col, (key, label) in zip(st.columns(len(previews)), previews):
            col.image(row[key], caption=label)
