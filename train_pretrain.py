import argparse, torch, torch.nn as nn, torch.optim as optim
from src.data import PretrainDataset, make_loader
from src.model import TimeSeriesEncoder, MaskedReconstructionHead
from src.trainer import train_epochs, count_params

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = PretrainDataset(args.data, seq_len=args.seq_len, stride=args.stride, mask_ratio=args.mask_ratio)
    dl = make_loader(ds, batch_size=args.batch, shuffle=True)
    in_channels = ds.X.shape[-1]

    encoder = TimeSeriesEncoder(in_channels, d_model=args.d_model, nhead=args.nhead, num_layers=args.layers)
    head = MaskedReconstructionHead(d_model=args.d_model, out_channels=in_channels)

    class PretrainModel(nn.Module):
        def __init__(self, enc, head): super().__init__(); self.enc=enc; self.head=head
        def forward(self, x): return self.head(self.enc(x))

    model = PretrainModel(encoder, head).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"Params: {count_params(model):,}")
    train_epochs(model, dl, loss_fn, opt, epochs=args.epochs, device=device, desc='pretrain')
    torch.save(encoder.state_dict(), args.out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--seq_len', type=int, default=64)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--mask_ratio', type=float, default=0.25)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--out', type=str, default='encoder.pt')
    args = p.parse_args()
    main(args)
