import argparse, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score
from src.data import AnomalyDataset, make_loader
from src.model import TimeSeriesEncoder, AnomalyHead
from src.trainer import count_params

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = AnomalyDataset(args.data, seq_len=args.seq_len, stride=args.stride, contam_prob=args.contam_prob)
    dl = make_loader(ds, batch_size=args.batch, shuffle=True)
    in_channels = ds.X.shape[-1]

    encoder = TimeSeriesEncoder(in_channels, d_model=args.d_model, nhead=args.nhead, num_layers=args.layers)
    if args.encoder:
        encoder.load_state_dict(torch.load(args.encoder, map_location=device))
    head = AnomalyHead(d_model=args.d_model)

    class AnomModel(nn.Module):
        def __init__(self, enc, head): super().__init__(); self.enc=enc; self.head=head
        def forward(self, x): return self.head(self.enc(x))

    model = AnomModel(encoder, head).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    print(f"Params: {count_params(model):,}")
    model.train()
    for epoch in range(1, args.epochs+1):
        total=0.0; n=0; preds=[]; labels=[]
        for x, y in dl:
            x=x.to(device); y=y.to(device)
            opt.zero_grad()
            logit = model(x)
            loss = bce(logit, y)
            loss.backward(); opt.step()
            total += loss.item()*x.size(0)
            n += x.size(0)
            preds.extend(torch.sigmoid(logit).detach().cpu().numpy().ravel().tolist())
            labels.extend(y.detach().cpu().numpy().ravel().tolist())
        auc = roc_auc_score(labels, preds) if len(set(labels))>1 else float('nan')
        print(f"epoch {epoch}/{args.epochs} loss={total/max(1,n):.4f} auc={auc:.3f}")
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
    p.add_argument('--out', type=str, default='anomaly.pt')
    p.add_argument('--contam_prob', type=float, default=0.15)
    args = p.parse_args()
    main(args)
