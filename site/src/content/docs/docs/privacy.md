---
title: Privacy
description: What the Aglaïa app and this website send, to whom, and what they do not.
---

*Last updated: 23 December 2026*

Aglaïa works on your computer. Your scans, projects and exports stay there,
unless you choose a feature that sends them somewhere. There is no account and
no advertising.

## The app

The app contacts the network in these cases only:

| When | Who receives it | What is sent |
|---|---|---|
| It looks for a new version: when you open **Report a bug** and, from version 1.0.2, once a day at startup | aglaia.bibli.cc | The version of Aglaïa, the system and its version, and the processor type. The country of the connection is recorded with them. No identifier. From version 1.0.2 a switch in the Settings turns this off. |
| You download a model | Hugging Face or GitHub | The download request |
| You open the **Plugins** tab or install a plugin | GitHub | The download request |
| You run OCR with a cloud engine, such as Mistral or an endpoint that you set | The provider that you chose | The page images, with your key for that provider |
| You send an export through a plugin | The destination that you set | The exported files |

As with any connection, the receiving server sees your IP address.

A bug report is a folder that the app writes on your computer. The app does not
send it: you decide what you publish.

The app keeps your keys for cloud services in the password store of your system.
Without such a store, and in command-line mode, it writes them to a file in its
data folder that only your account can read.

## This website

- **Visit counts.** The site uses
  [Cloudflare Web Analytics](https://www.cloudflare.com/web-analytics/). It
  counts page views, referring sites and countries. Cloudflare states that it
  uses no cookie and no local storage for this, and does not fingerprint
  visitors.
- **GitHub stars.** The home page asks GitHub for the number of stars of the
  project, so GitHub receives a request from your browser.
- **Hosting.** Cloudflare hosts the site and handles the requests to it.

## Contact

Write to [aglaia@bibli.cc](mailto:aglaia@bibli.cc).
