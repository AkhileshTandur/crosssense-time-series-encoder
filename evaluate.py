import argparse, torch
import matplotlib.pyplot as plt
import numpy as np
from src.data import load_series_csv, make_windows
from src.model import TimeSeriesEncoder, ForecastHead

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arr = load_series_csv(args.data)
    X, y = make_windows(arr, seq_len=args.seq_len, stride=args.stride)
    in_channels = X.shape[-1]

    # 1) Build encoder + head
    enc = TimeSeriesEncoder(in_channels, d_model=args.d_model, nhead=args.nhead, num_layers=args.layers)
    head = ForecastHead(d_model=args.d_model, out_channels=in_channels)

    # 2) Load weights:
    #    - always load the pretrained encoder (good practice)
    enc.load_state_dict(torch.load(args.encoder, map_location=device))
    #    - if forecast weights are provided, load head (and enc updates if any)
    if args.forecast:
        state = torch.load(args.forecast, map_location=device)
        # state was saved from the ForecastModel with keys like 'enc.*' and 'head.*'
        enc_state = {k.split("enc.",1)[1]: v for k,v in state.items() if k.startswith("enc.")}
        head_state = {k.split("head.",1)[1]: v for k,v in state.items() if k.startswith("head.")}
        if enc_state:
            try: enc.load_state_dict(enc_state, strict=False)
            except: pass
        if head_state:
            head.load_state_dict(head_state, strict=True)
        else:
            print("Warning: forecast state dict not found for head; evaluating with randomly init head.")

    model = torch.nn.Sequential(enc, head).to(device)
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(X[:1024]).to(device)
        preds = model(x).cpu().numpy()

    mae = np.mean(np.abs(preds - y[:preds.shape[0]]))
    print(f"Forecast MAE (first 1024 samples): {mae:.4f}")

    plt.figure()
    plt.plot(preds[:200,0], label='pred_channel0')
    plt.plot(y[:200,0], label='true_channel0')
    plt.legend()
    plt.title('Next-step forecast (channel 0)')
    plt.savefig('forecast_preview.png', bbox_inches='tight')
    print('Saved plot: forecast_preview.png')

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--seq_len', type=int, default=64)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--encoder', type=str, default='encoder.pt')   # pretrained backbone
    p.add_argument('--forecast', type=str, default='forecast.pt') # trained head (and possibly enc)
    args = p.parse_args()
    main(args)
