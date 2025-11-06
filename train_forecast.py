import argparse, torch, torch.nn as nn, torch.optim as optim
from src.data import ForecastDataset, make_loader
from src.model import TimeSeriesEncoder, ForecastHead
from src.trainer import train_epochs, count_params

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = ForecastDataset(args.data, seq_len=args.seq_len, stride=args.stride)
    dl = make_loader(ds, batch_size=args.batch, shuffle=True)
    in_channels = ds.X.shape[-1]

    encoder = TimeSeriesEncoder(in_channels, d_model=args.d_model, nhead=args.nhead, num_layers=args.layers)
    if args.encoder:
        encoder.load_state_dict(torch.load(args.encoder, map_location=device))
    head = ForecastHead(d_model=args.d_model, out_channels=in_channels)

    class ForecastModel(nn.Module):
        def __init__(self, enc, head): super().__init__(); self.enc=enc; self.head=head
        def forward(self, x): return self.head(self.enc(x))

    model = ForecastModel(encoder, head).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()

    print(f"Params: {count_params(model):,}")
    train_epochs(model, dl, loss_fn, opt, epochs=args.epochs, device=device, desc='forecast')
    torch.save(model.state_dict(), args.out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--seq_len', type=int, default=64)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--encoder', type=str, default='encoder.pt')
    p.add_argument('--out', type=str, default='forecast.pt')
    args = p.parse_args()
    main(args)
