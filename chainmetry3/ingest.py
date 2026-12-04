"""CLI wrapper for official BTS dataset exports supplied by the user."""
import argparse
from pathlib import Path
from .port_data import save_port_export

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',required=True,help='Downloaded BTS CSV or XLSX; do not use generated/sample metrics')
    p.add_argument('--output-dir',default=str(Path(__file__).resolve().parents[1]/'data/external/bts_port'))
    a=p.parse_args()
    path,manifest=save_port_export(a.csv,a.output_dir)
    print('Saved:',path,'\nManifest:',manifest)
if __name__=='__main__':main()
