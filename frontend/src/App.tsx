import * as stylex from '@stylexjs/stylex';
import { listFiles, listSessions, useLoaded } from './api';
import { ChatScreen } from './ChatScreen';
import { FilesScreen } from './FilesScreen';
import { filesHref, useRoute } from './route';
import { SessionsScreen } from './SessionsScreen';
import { Sidebar } from './Sidebar';
import { colors } from './tokens.stylex';
import { useUploads } from './uploads';
import { useChat } from './useChat';

const styles = stylex.create({
  page: {
    display: 'flex',
    height: '100vh',
    backgroundColor: colors.page,
    color: colors.text,
  },
  main: { flex: 1, minWidth: 0, height: '100%' },
});

export function App() {
  const route = useRoute();
  // Everything that is in flight lives here, above the router, so changing screens never
  // drops it: the answers being streamed per session and the uploads.
  const sessions = useLoaded(listSessions);
  const files = useLoaded(listFiles);
  const chat = useChat({
    onSessionsChanged: sessions.reload,
    onNavigateToSession: (id) => {
      window.location.hash = `#/chat/${id}`;
    },
  });
  const uploads = useUploads(files.reload);

  return (
    <div {...stylex.props(styles.page)}>
      <Sidebar route={route} sessions={sessions} files={files} streamingIds={chat.streamingIds} />
      <div {...stylex.props(styles.main)}>
        {route.screen === 'chat' && (
          <ChatScreen chat={chat} uploads={uploads} sessionId={route.sessionId} />
        )}
        {route.screen === 'files' && (
          <FilesScreen
            files={files}
            uploads={uploads}
            selectedFile={route.file}
            filePage={route.page}
            onSelectFile={(name, page = 1) => {
              window.location.hash = filesHref(name, page);
            }}
          />
        )}
        {route.screen === 'sessions' && (
          <SessionsScreen
            sessions={sessions}
            streamingIds={chat.streamingIds}
            onDeleted={chat.dropSession}
          />
        )}
      </div>
    </div>
  );
}
