---
title: "How Can a Server Referee a Puzzle It Is Not Allowed to See? Building OneImage.fyi"
date: 2026-12-14 11:15:00 +0100
excerpt: "One image. Many players. One shared puzzle—and a server that never sees your photo. Here is the story and security design behind OneImage.fyi."
categories:
  - Project
  - Game Dev
  - Security
tags:
  - OneImage.fyi
  - Multiplayer Game
  - End-to-End Encryption
  - Privacy
  - Cryptography
header:
  teaser: assets/oneimage/cover.png
---

**One image. Many players. One shared puzzle.**

Have you ever tried to play a quick online jigsaw puzzle with someone you care about—maybe a partner in another city, a group of friends on a voice call, or a remote team taking a Friday break—only to immediately run into friction? Half the sites feel clunky on a phone, the other half make everyone create an account before they can even touch a piece, and if you want to use a personal photo, you end up uploading it in plaintext to someone else's server.

That little frustration got me thinking about a fun engineering puzzle of its own:

What if you could drop any photo into a browser, send a link to a friend, and solve it together in real time—while the server **referees every single move** so nobody can cheat, **tracks scores**, and **never, ever sees the image**?

Wait—how can a server validate puzzle placements and even gate "peek" hints if it has no idea what the picture looks like?

That exact question is what led me to build [**OneImage.fyi**](https://oneimage.fyi).

![OneImage.fyi multiplayer puzzle board](/assets/oneimage/screenshot-01.png)

---

## Why I Wanted to Build This

I have always loved small, social web games that you can open in a tab and start playing within ten seconds. No app store download, no "verify your email" loop, and no awkward setup. Just *click a link, pick a nickname, and play*.

When you are building a puzzle game around **personal images**—a vacation snapshot, a pet photo, a couple's selfie, or a silly meme—privacy stops being a nice-to-have. People shouldn't have to wonder where their photos are stored or who can look at them just to have a ten-minute game night.

At the same time, multiplayer games are only fun when the rules feel fair. If a player's browser had the full solution sitting in memory or in a predictable network response, anyone who opened their developer tools could spoil the board. So I wanted **all three**:

1. **Zero-knowledge privacy for the image** — the server stores only encrypted bytes it can never decrypt.
2. **Authoritative game state on the server** — the server decides which moves are valid, locks solved pieces for everyone, and keeps the scoreboard honest.
3. **Smooth play everywhere** — whether someone joins on a big desktop monitor or on a phone with pinch-to-zoom, the board should feel responsive and natural.

---

## The Core Trick: Splitting *Pixels* From *Coordinates*

So how do you referee a puzzle you are not allowed to see?

The key insight is that a puzzle server does not actually need to know *what* is drawn on a tile. It only needs to know **which tile index belongs at which slot on the board**. By cleanly separating the **visual pixels** (encrypted end-to-end) from the **abstract coordinates** (validated on the server), both goals click into place.

Here is how a game unfolds behind the scenes:

### 1. Client-Side Slicing and a Shuffled Texture Atlas

When a host picks an image, their browser does all the preparation before a single byte is uploaded. It slices the image into pieces, packs those pieces into a **shuffled texture atlas** (so even the tile order doesn't give anything away), and encrypts the atlas locally using **AES-256-GCM**.

The encryption keys are derived via **HKDF (SHA-256)** from a fresh, random 256-bit room key. Each encrypted blob also binds **Additional Authenticated Data (AAD)** to the specific room, game round, and asset type, so ciphertext from one room or round can never be replayed or transplanted into another.

### 2. Room Keys That Stay in the URL `#fragment`

When the host shares an invite link, the room key lives exclusively in the URL's `#fragment` (for example, `https://oneimage.fyi/room/ABCD1234#<roomKey>`). Because browsers never include the `#fragment` in HTTP requests, the server never sees the key. Only the people who actually hold the invite link can derive the key needed to decrypt and render the tiles.

### 3. Joining by Short Code Without Giving Up Encryption

Of course, pasting a long invite URL on a phone or reading it out loud on a call isn't always convenient. Sometimes you just want to type a short room code and jump in.

To make code-only joins work without sending the room key to the server in plaintext, OneImage.fyi uses an **ECDH (P-256) key relay**. The joining player's browser generates an ephemeral key pair and sends its public key. An existing player in the room wraps the room key specifically for that requester's public key and relays it back—so the server only ever forwards an encrypted envelope it cannot open.

To make sure everyone in the room is looking at the exact same key, the UI also displays a **4-emoji key fingerprint** derived from a SHA-256 hash of the room key. And if a host wants maximum strictness, they can toggle link-only privacy mode so code-based key relay is disabled altogether.

### 4. Authoritative Answer Key and Fair "Peek" Tickets

Once the encrypted atlas is uploaded, the server receives only the ciphertext and the **answer key**—the mapping of which shuffled piece belongs to which board slot. Players never receive that answer key, so every swap is validated on the server before a piece snaps and locks for the whole room.

What if you get stuck and want to peek at the original photo? The same room key derives a separate reveal key, and the host uploads an encrypted copy of the full image. Even though players already hold the room key, **the server gates access to the reveal ciphertext**. When you request a peek, the server first deducts the peek score penalty and then issues a **short-lived, single-use ticket** to fetch that encrypted reveal blob. And since the host already saw the photo before starting the game, they begin the round with one peek penalty already on the board. Fair is fair!

---

## 11 Puzzle Shapes and Modes for Every Mood

Classic square grids and traditional jigsaw tabs are great, but half the fun of a digital puzzle is breaking away from what cardboard can do. OneImage.fyi supports **11 different piece shapes**—squares, rectangles, classic jigsaw, triangles, diamonds, hexagons, pentagons, crosses, circles, ellipses, and arrows. Solving a portrait cut into interlocking hexagons or arrows changes how your brain scans for edges and colors, making even a quick warm-up round feel surprisingly fresh.

I also wanted the game to work whether you have a group ready or just five minutes to yourself, so there are a few ways to jump in:

* **Private Host & Invite:** Upload any photo, choose your piece count and geometry, and optionally let players approve the image and settings before the timer starts.
* **Mystery Pool:** Jump into curated community and mystery puzzles where nobody knows what the final image is until the pieces start locking together.
* **Daily Puzzle & Leaderboard:** Take on a fresh daily board and compare your time and accuracy with other players—or play alongside bots if you want a bit of friendly competition while practicing solo.

![OneImage.fyi puzzle gameplay and geometry](/assets/oneimage/screenshot-02.png)

---

## Come Play a Round!

OneImage.fyi is live, free to play, and does not ask you to create an account just to join a room. Whether you want to test your speed on today's Daily Puzzle, explore the Mystery Pool, or challenge a friend with a private photo, I would love for you to give it a spin:

👉 **Play live:** [https://oneimage.fyi](https://oneimage.fyi)

If you try a room with friends, notice any quirks on your device, or have ideas for new puzzle shapes and modes, feel free to drop a comment below—I am always happy to chat about the game and what to add next!
