# EOI Reviewer

## Viewing Dash Over SSH

Create the uv environment from the committed lockfile:

```bash
uv sync
```

Run the EOI dashboard on the server:

```bash
uv run python src/eoi_dashboard.py
```

The dashboard listens only on localhost by default, equivalent to:

```python
app.run(host="127.0.0.1", port=8050, debug=False)
```

From the outside computer (e.g. your MacBook), connect with an SSH tunnel with your `username` to `server_address`:

```bash
ssh -N -L 8050:127.0.0.1:8050 username@server_address
```

Then open this URL in a browser on the outside computer:

```text
http://127.0.0.1:8050
```

The Dash app stays private on server; the browser traffic is forwarded through SSH.
