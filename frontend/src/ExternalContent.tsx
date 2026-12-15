import { createContext, useContext, useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import { webUrl } from './webUrl';

const InLink = createContext(false);

function RemoteImage({ url, alt }: { url: URL; alt: string }) {
  // Rendering a conversation, even with its reasoning folded, must not send
  // a request to a server chosen by the author of the Markdown.
  const [approved, setApproved] = useState(false);
  if (approved) {
    return <img src={url.href} alt={alt} referrerPolicy="no-referrer" />;
  }
  return (
    <button type="button" onClick={() => setApproved(true)}>
      Load image from {url.host}{alt && ': ' + alt}
    </button>
  );
}

const components: Components = {
  a({ href, title, children }) {
    const url = webUrl(href);
    if (!url) return <>{children}</>;
    return (
      <a href={url.href} title={title} target="_blank" rel="noopener noreferrer">
        <InLink.Provider value={true}>{children}</InLink.Provider>
      </a>
    );
  },
  img: function MarkdownImage({ src, alt }) {
    const inLink = useContext(InLink);
    const url = webUrl(src);
    // Keep an image link accessible without nesting a button in an anchor.
    if (!url || inLink) return <>{alt || '[Image]'}</>;
    // React may reuse a position between stream deltas; approval is URL-specific.
    return <RemoteImage key={url.href} url={url} alt={alt ?? ''} />;
  },
};

export function Markdown({ children }: { children: string }) {
  return <ReactMarkdown components={components}>{children}</ReactMarkdown>;
}
