import argparse
import lightkurve as lk

# TIC lookup lives in the package: it maps Gaia DR4 ids to TIC via MAST and
# only falls back to VizieR (CDS) when MAST cannot answer.
from src.lightcurvequery_core.fetchers import get_tic


def get_crowdsap_lightkurve(tic_id):
    if len(str(tic_id)) > 10:          # looks like a Gaia (DR4/DR3) source_id
        from src.lightcurvequery_core.resolve import canonical_source_id
        tic_id = get_tic(canonical_source_id(tic_id))
        if "No TIC" in tic_id or "Error" in tic_id:
            return tic_id

    # Search for the light curve
    search_result = lk.search_lightcurve(f'TIC {tic_id}', mission='TESS')

    # Check if any light curves were found
    if len(search_result) == 0:
        return f"No light curves found for TIC {tic_id}."

    # Download the light curve file
    lcs = search_result.download_all()
    
    crowdsaps = []
    for lc in lcs:
        # Access the header information
        header = lc.meta

        # Extract the CROWDSAP value
        crowdsaps.append(header.get('CROWDSAP', 'CROWDSAP not found'))
        
    return crowdsaps


def main():
    parser = argparse.ArgumentParser(description='Retrieve CROWDSAP value for a given TIC ID using lightkurve.')
    parser.add_argument('tic_id', type=str, help='TIC ID (or Gaia DR4 source_id) of the target')
    args = parser.parse_args()

    crowdsap = get_crowdsap_lightkurve(args.tic_id)
    print(f"CROWDSAP: {crowdsap}")


if __name__ == '__main__':
    main()
